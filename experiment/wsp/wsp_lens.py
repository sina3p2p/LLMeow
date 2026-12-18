"""Logit-lens: at which layer is the Spanish word hiding inside the English
animal's hidden state? Dev classes only. Then a few layer-restore grafts on
the finetuned model, scored by image loss.
"""
import ast
import json
import random

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from image_lm import ImageLM

RUN = "runs/imnet_animals_2d"
BASE_ID = "Qwen/Qwen2.5-0.5B"
BASE_FILE = ("/Users/sina/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/"
             "060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors")


def dev_es(label_names):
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


def animal(phrase):
    for art in ("una ", "un "):
        if phrase.startswith(art):
            return phrase[len(art):]
    return phrase


@torch.no_grad()
def last_hiddens(model, tok, texts, device, batch=8):
    chunks = []
    for i in range(0, len(texts), batch):
        enc = [tok.encode(t, add_special_tokens=False) for t in texts[i:i + batch]]
        width = max(len(e) for e in enc)
        pad = tok.eos_token_id
        ids = torch.full((len(enc), width), pad, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for j, e in enumerate(enc):
            ids[j, width - len(e):] = torch.tensor(e, device=device)
            mask[j, width - len(e):] = 1
        out = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        chunks.append(torch.stack([h[:, -1, :].float().cpu() for h in out.hidden_states]))
    return torch.cat(chunks, 1)


def main():
    cfg = json.load(open(f"{RUN}/run_config.json"))
    label_names = cfg["label_names"]
    es = dev_es(label_names)
    dev = list(es)
    device = "mps"
    print("loading base...", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_ID, torch_dtype=torch.float32, attn_implementation="sdpa").to(device).eval()
    E = base.get_input_embeddings().weight.detach().float().cpu()
    norm = base.model.norm

    texts = [f"a photo of a {n}" for n in dev]
    H = last_hiddens(base, tok, texts, device)
    # target token sets
    targets = []
    for n in dev:
        ids = tok.encode(" " + animal(es[n]), add_special_tokens=False)
        # also the no-space tokenization
        ids += tok.encode(animal(es[n]), add_special_tokens=False)
        targets.append(set(ids))

    print("\nlogit lens: min rank of a target Spanish token, and top-5 decoded", flush=True)
    print(f"{'layer':>5} {'median':>8} {'min':>6} {'#top50':>7} {'#top200':>8}")
    for layer in list(range(0, H.shape[0], 2)) + [H.shape[0] - 1]:
        h = H[layer].to(device)
        # final norm
        hn = norm(h)
        logits = (hn.float() @ E.T.to(device)).cpu()
        ranks = []
        n50 = n200 = 0
        for i, n in enumerate(dev):
            order = torch.argsort(logits[i], descending=True)
            pos = {int(t): r for r, t in enumerate(order.tolist())}
            rank = min(pos[t] for t in targets[i] if t in pos)
            ranks.append(rank)
            n50 += rank < 50
            n200 += rank < 200
        rs = torch.tensor(ranks)
        print(f"{layer:5d} {int(rs.median()):8d} {int(rs.min()):6d} {n50:7d} {n200:8d}")
        if layer in (8, 16, 24, H.shape[0] - 1):
            # show a few classes
            logits_l = logits
            for i, n in enumerate(dev[:6]):
                top = torch.topk(logits_l[i], 5).indices.tolist()
                print(f"    {n:20} rank {ranks[i]:5d} top {[tok.decode([t]) for t in top]}")

    del base, H, E
    torch.mps.empty_cache()

    # ---------- grafts ----------
    print("\nloading finetuned for grafts...", flush=True)
    lm = ImageLM.load(RUN)
    lm.model.eval()
    # val images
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
        for gi in by_class.get(label_names.index(n), [])[:2]:
            items.append((n, gi))
    gis = [gi for _, gi in items]
    texts_en = [lm.prompts[label_names.index(n)] for n, _ in items]
    texts_es = [f"una foto de {es[n]}" for n, _ in items]
    texts_un = ["a photo"] * len(items)

    from wsp_probe import mean_loss
    backup = {k: v.detach().clone() for k, v in lm.model.state_dict().items()}
    base_w = {}
    with safe_open(BASE_FILE, framework="pt") as f:
        for k in f.keys():
            if k.startswith("model.layers."):
                base_w[k] = f.get_tensor(k)

    # template embedding edit on top of whatever the modules are
    tok_ft = lm.tokenizer
    en_ids = set()
    for p in lm.prompts:
        en_ids.update(tok_ft.encode(p, add_special_tokens=False))
    pairs = (("una", "a"), ("Ġuna", "Ġa"), ("Ġun", "Ġa"), ("un", "a"),
             ("Ġfoto", "Ġphoto"), ("foto", "photo"), ("Ġde", "Ġof"), ("de", "of"))
    tmpl = []
    for a, b in pairs:
        ia, ib = tok_ft.convert_tokens_to_ids(a), tok_ft.convert_tokens_to_ids(b)
        if ia is None or ib is None or ia in en_ids or ia >= lm.code_start:
            continue
        tmpl.append((ia, ib))

    def restore_all():
        with torch.no_grad():
            for k, v in backup.items():
                lm.model.state_dict()[k].copy_(v)

    def apply_template():
        E = lm.model.get_input_embeddings().weight
        with torch.no_grad():
            for ia, ib in tmpl:
                E[ia].copy_(backup["model.embed_tokens.weight"][ib])

    def graft(pred):
        """pred(key) -> bool, copy base weight over ft."""
        n = 0
        with torch.no_grad():
            sd = lm.model.state_dict()
            for k, w in base_w.items():
                if k in sd and pred(k) and tuple(sd[k].shape) == tuple(w.shape):
                    sd[k].copy_(w.to(sd[k].device, dtype=sd[k].dtype))
                    n += 1
        return n

    def score(tag):
        en = mean_loss(lm, texts_en, gis, codes)
        esl = mean_loss(lm, texts_es, gis, codes)
        un = mean_loss(lm, texts_un, gis, codes)
        steer = 100 * (un - esl) / max(un - en, 1e-9)
        print(f"  {tag:28} en {en:.4f} es {esl:.4f} un {un:.4f} steer {steer:7.1f}%", flush=True)

    print("\n=== grafts (template embeddings always copied) ===", flush=True)
    restore_all(); apply_template(); score("template only")

    def layer_of(k):
        return int(k.split(".")[2])

    configs = [
        ("mlp 0-7", lambda k: ".mlp." in k and layer_of(k) <= 7),
        ("mlp 0-15", lambda k: ".mlp." in k and layer_of(k) <= 15),
        ("mlp all", lambda k: ".mlp." in k),
        ("attn 0-7", lambda k: ".self_attn." in k and layer_of(k) <= 7),
        ("attn all", lambda k: ".self_attn." in k),
        ("full 0-7", lambda k: layer_of(k) <= 7),
        ("full 0-15", lambda k: layer_of(k) <= 15),
        ("full 0-3", lambda k: layer_of(k) <= 3),
    ]
    for name, pred in configs:
        restore_all()
        n = graft(pred)
        apply_template()
        score(f"{name} ({n} tensors)")

    # interpolation of every MLP tensor halfway back to base
    restore_all()
    with torch.no_grad():
        sd = lm.model.state_dict()
        for k, w in base_w.items():
            if ".mlp." in k and k in sd and tuple(sd[k].shape) == tuple(w.shape):
                b = w.to(sd[k].device, dtype=sd[k].dtype)
                sd[k].copy_(0.5 * sd[k] + 0.5 * b)
    apply_template()
    score("mlp 50/50 all")


if __name__ == "__main__":
    main()
