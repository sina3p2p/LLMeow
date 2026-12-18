"""Can the model name the Spanish word, and does copying that row steer images?

Only dev-class Spanish names are printed or scored. Translations of other
classes are not requested.
"""
import ast
import json
import random

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM

from image_lm import ImageLM

RUN = "runs/imnet_animals_2d"
BASE_ID = "Qwen/Qwen2.5-0.5B"
PER_CLASS = 2


def load_es_dev(label_names):
    tree = ast.parse(open("wsp_eval.py").read())
    es = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ES" for t in node.targets):
            es = ast.literal_eval(node.value)
    named = [n for n in es if n in label_names]
    rng = random.Random(0)
    rng.shuffle(named)
    dev = sorted(named[:len(named) // 2])
    return {n: es[n] for n in dev}


def val_items(label_names, dev):
    cfg = json.load(open(f"{RUN}/run_config.json"))
    seed = cfg["config"].get("SEED", 0)
    val_images = cfg["config"].get("VAL_IMAGES", 2000)
    d = torch.load("datasets/imagenet_animals.pt", mmap=True)
    groups = d["groups"]
    uniq = groups.unique()
    g = torch.Generator().manual_seed(seed)
    val_groups = set(uniq[torch.randperm(len(uniq), generator=g)[:val_images]].tolist())
    V = d.get("views_per_image", 2)
    first = torch.arange(0, len(groups), V)
    img_labels = d["labels"][first]
    codes = d["codes"][first]
    by_class = {}
    for gi in sorted(val_groups):
        by_class.setdefault(int(img_labels[gi]), []).append(gi)
    items = []
    for n in dev:
        for gi in by_class.get(label_names.index(n), [])[:PER_CLASS]:
            items.append((n, gi))
    return items, codes


@torch.no_grad()
def mean_loss(lm, texts, gis, codes, batch=16):
    dev = lm.device
    total, count = 0.0, 0
    for i in range(0, len(gis), batch):
        t, gb = texts[i:i + batch], gis[i:i + batch]
        c = codes[gb].long().to(dev)
        pids, pmask = lm.encode_texts(t)
        ids, mask, pos = lm.build_inputs(None, c, prompt_ids=pids, prompt_mask=pmask)
        h = lm.model.model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1],
                           position_ids=pos[..., :-1]).last_hidden_state
        logits = lm.image_logits(h[:, pids.shape[1]:])
        total += F.cross_entropy(logits.float().reshape(-1, lm.codebook), c.reshape(-1),
                                 reduction="sum").item()
        count += c.numel()
    return total / count


@torch.no_grad()
def greedy(model, tok, prompts, n_new=8, device="mps"):
    # left-pad so one forward covers the batch
    enc = [tok.encode(p, add_special_tokens=False) for p in prompts]
    width = max(len(e) for e in enc)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((len(enc), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, e in enumerate(enc):
        ids[i, width - len(e):] = torch.tensor(e, device=device)
        mask[i, width - len(e):] = 1
    outs = [[] for _ in enc]
    for _ in range(n_new):
        logits = model(input_ids=ids, attention_mask=mask).logits[:, -1]
        nxt = logits.argmax(-1)
        ids = torch.cat([ids, nxt[:, None]], 1)
        mask = torch.cat([mask, torch.ones(len(enc), 1, dtype=torch.long, device=device)], 1)
        for i, t in enumerate(nxt.tolist()):
            outs[i].append(t)
            if t == tok.eos_token_id:
                pass
    return outs


def main():
    cfg = json.load(open(f"{RUN}/run_config.json"))
    label_names = cfg["label_names"]
    dev_es = load_es_dev(label_names)
    dev = list(dev_es)
    print("dev", ", ".join(dev), flush=True)

    print("loading base model...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float32,
                                                attn_implementation="sdpa").to("mps").eval()
    tok = base.tokenizer if hasattr(base, "tokenizer") else None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_ID)

    formats = {
        "dict": "house: casa\nwater: agua\nred: rojo\nwhite: blanco\ngreen: verde\nbig: grande\n{en}:",
        "photo": ("a photo of a house\nuna foto de una casa\n"
                  "a photo of a red car\nuna foto de un carro rojo\n"
                  "a photo of a {en}\nuna foto de"),
        "means": 'The Spanish word for "{en}" is "',
    }

    def show(model, tag):
        print(f"\n===== {tag} =====", flush=True)
        for name, fmt in formats.items():
            prompts = [fmt.format(en=n) for n in dev]
            outs = greedy(model, tok, prompts, n_new=6)
            hit = 0
            print(f"\n-- {name} --")
            for n, ids in zip(dev, outs):
                text = tok.decode(ids)
                target = dev_es[n]
                # content words of the target, lowercased, skip articles
                words = [w for w in target.lower().replace("á", "a").replace("é", "e")
                         .replace("í", "i").replace("ó", "o").replace("ú", "u").replace("ñ", "n").split()
                         if w not in ("un", "una", "el", "la", "de")]
                norm = (text.lower().replace("á", "a").replace("é", "e").replace("í", "i")
                        .replace("ó", "o").replace("ú", "u").replace("ñ", "n"))
                ok = all(w in norm for w in words) if words else False
                # also a softer hit: any content word
                soft = any(w in norm for w in words) if words else False
                hit += int(ok)
                print(f"  {n:22} target {target!r:28} got {text!r:30} {'OK' if ok else ('soft' if soft else 'MISS')}")
            print(f"  exact-content hits {hit}/{len(dev)}")

    show(base, "BASE")
    del base
    torch.mps.empty_cache()

    print("\nloading finetuned...", flush=True)
    lm = ImageLM.load(RUN)
    lm.model.eval()
    show(lm.model, "FINETUNED")

    # layer deltas
    print("\n===== weight change base vs ft =====", flush=True)
    path = ("/Users/sina/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/"
            "060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors")
    ft_sd = {k: v.detach().float().cpu() for k, v in lm.model.state_dict().items()}
    with safe_open(path, framework="pt") as f:
        keys = [k for k in f.keys() if k in ft_sd and tuple(f.get_slice(k).get_shape()) == tuple(ft_sd[k].shape)]
        # group by layer
        groups = {}
        for k in keys:
            b = f.get_tensor(k).float()
            a = ft_sd[k]
            num = (a - b).norm().item()
            den = b.norm().item()
            top = k.split(".")
            if top[0] == "model" and len(top) > 2 and top[1] == "layers":
                g = f"layer {int(top[2]):02d} {top[3]}"
            else:
                g = k
            groups.setdefault(g, [0.0, 0.0])
            groups[g][0] += num ** 2
            groups[g][1] += den ** 2
    for g, (n2, d2) in sorted(groups.items()):
        print(f"  {g:28} rel {n2 ** 0.5 / max(d2, 1e-8) ** 0.5:.4f}")

    items, codes = val_items(label_names, dev)
    gis = [gi for _, gi in items]

    def es_animal(n):
        s = dev_es[n]
        for art in ("una ", "un "):
            if s.startswith(art):
                return s[len(art):]
        return s

    def texts(kind, order_flip=False):
        out = []
        for n, _ in items:
            if kind == "en":
                name = n
                if order_flip and " " in name:
                    parts = name.split(" ")
                    name = " ".join(reversed(parts))
                out.append(f"a photo of a {name}" if order_flip else lm.prompts[label_names.index(n)])
            elif kind == "es":
                out.append(f"una foto de {dev_es[n]}")
            elif kind == "uncond":
                out.append("a photo")
            else:
                raise ValueError(kind)
        return out

    print("\n===== losses =====", flush=True)
    for kind in ("en", "es", "uncond"):
        print(f"  {kind:10} {mean_loss(lm, texts(kind), gis, codes):.4f}", flush=True)
    # word order flip on the multiword subset, but score all classes (single word unchanged)
    flipped = []
    for n, _ in items:
        if " " in n:
            parts = n.split(" ")
            flipped.append(f"a photo of a {' '.join(reversed(parts))}")
        else:
            flipped.append(lm.prompts[label_names.index(n)])
    print(f"  {'orderflip':10} {mean_loss(lm, flipped, gis, codes):.4f}", flush=True)

    E = lm.model.get_input_embeddings().weight
    saved = E.detach().clone()
    en_ids = set()
    for p in lm.prompts:
        en_ids.update(lm.tokenizer.encode(p, add_special_tokens=False))
    template = {
        "una": "a", "Ġuna": "Ġa", "Ġun": "Ġa", "un": "a",
        "Ġfoto": "Ġphoto", "foto": "photo", "Ġde": "Ġof", "de": "of",
    }

    def tid(s):
        i = lm.tokenizer.convert_tokens_to_ids(s)
        return i

    def apply_template():
        with torch.no_grad():
            for a, b in template.items():
                ia, ib = tid(a), tid(b)
                if ia is None or ib is None or ia in en_ids or ia >= lm.code_start:
                    continue
                E[ia].copy_(saved[ib])

    def restore():
        with torch.no_grad():
            E.copy_(saved)

    # Build a translation patch from the BASE model completions of the photo format.
    # Reload base quickly for the ids we already can reproduce... we deleted it.
    # Use finetuned completions? We'll build from a fresh base pass of the best format
    # stored above — recompute photo-format with base again so the patch is explicit.
    print("\nreloading base for the patch tokens...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float32,
                                                attn_implementation="sdpa").to("mps").eval()
    photo = ("a photo of a house\nuna foto de una casa\n"
             "a photo of a red car\nuna foto de un carro rojo\n"
             "a photo of a {en}\nuna foto de")
    outs = greedy(base, tok, [photo.format(en=n) for n in dev], n_new=6)
    del base
    torch.mps.empty_cache()

    # map translated token -> list of english content embedding targets
    tmpl_en = set(lm.tokenizer.encode("a photo of a", add_special_tokens=False))
    buckets = {}
    for n, ids in zip(dev, outs):
        en_c = [i for i in lm.tokenizer.encode(lm.prompts[label_names.index(n)], add_special_tokens=False)
                if i not in tmpl_en]
        if not en_c:
            continue
        target = saved[en_c].float().mean(0)
        for i in ids:
            if i in en_ids or i >= lm.code_start:
                continue
            # skip obvious punctuation / newline
            piece = lm.tokenizer.convert_ids_to_tokens(i)
            if piece in ("\n", "Ċ", "<|endoftext|>", ".", ",", ":", '"', "Ġ"):
                continue
            buckets.setdefault(i, []).append((n, target, piece))
    print(f"translation tokens to edit: {len(buckets)}", flush=True)
    for i, vs in list(buckets.items())[:40]:
        print(f"  {lm.tokenizer.convert_ids_to_tokens(i)!r:15} <- {[n for n, _, _ in vs]}")

    apply_template()
    with torch.no_grad():
        for i, vs in buckets.items():
            E[i].copy_(torch.stack([t for _, t, _ in vs]).mean(0))
    es_loss = mean_loss(lm, texts("es"), gis, codes)
    en_loss = mean_loss(lm, texts("en"), gis, codes)
    print(f"  translate+tmpl es {es_loss:.4f}  en {en_loss:.4f}", flush=True)
    restore()


if __name__ == "__main__":
    main()
