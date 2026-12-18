"""Probe embedding alignment and a few closed-form embedding edits.

Dev classes only. Baseline Qwen embeddings are used as geometry, never as a
source of test-split Spanish animal names.
"""
import ast
import json
import random

import torch
import torch.nn.functional as F
from safetensors import safe_open

from image_lm import ImageLM

RUN = "runs/imnet_animals_2d"
BASE = ("/Users/sina/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/"
        "060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors")
PER_CLASS = 2


def load_es():
    tree = ast.parse(open("wsp_eval.py").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("ES dict not found")


def dev_names(es, label_names):
    named = [n for n in es if n in label_names]
    rng = random.Random(0)
    rng.shuffle(named)
    return sorted(named[:len(named) // 2])


def val_index(label_names):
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
    codes_v0 = d["codes"][first]
    by_class = {}
    for gi in sorted(val_groups):
        by_class.setdefault(int(img_labels[gi]), []).append(gi)
    return by_class, codes_v0


@torch.no_grad()
def mean_loss(lm, texts, gis, codes_v0, batch=16):
    dev = lm.device
    total, count = 0.0, 0
    for i in range(0, len(gis), batch):
        t, gb = texts[i:i + batch], gis[i:i + batch]
        codes = codes_v0[gb].long().to(dev)
        pids, pmask = lm.encode_texts(t)
        ids, mask, pos = lm.build_inputs(None, codes, prompt_ids=pids, prompt_mask=pmask)
        h = lm.model.model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1],
                           position_ids=pos[..., :-1]).last_hidden_state
        logits = lm.image_logits(h[:, pids.shape[1]:])
        total += F.cross_entropy(logits.float().reshape(-1, lm.codebook), codes.reshape(-1),
                                 reduction="sum").item()
        count += codes.numel()
    return total / count


def normed(x):
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def main():
    es = load_es()
    cfg = json.load(open(f"{RUN}/run_config.json"))
    label_names = cfg["label_names"]
    dev = dev_names(es, label_names)
    print(f"dev ({len(dev)}): {', '.join(dev)}", flush=True)

    print("loading model...", flush=True)
    lm = ImageLM.load(RUN)
    lm.model.eval()
    tok = lm.tokenizer
    E = lm.model.get_input_embeddings().weight
    print(f"embed {tuple(E.shape)} tied {lm.tied_embeddings} code_start {lm.code_start}", flush=True)

    with safe_open(BASE, framework="pt") as f:
        Eb = f.get_tensor("model.embed_tokens.weight").float()
    print(f"base embed {tuple(Eb.shape)}", flush=True)
    n_base = Eb.shape[0]
    Ef = E[:n_base].detach().float().cpu()
    delta = (Ef - Eb).norm(dim=-1)
    print(f"text-row move: median {delta.median():.4f}  mean {delta.mean():.4f}  "
          f"p99 {delta.quantile(0.99):.4f}  max {delta.max():.3f}", flush=True)

    en_ids = set()
    for p in lm.prompts:
        en_ids.update(tok.encode(p, add_special_tokens=False))
    en_ids.update(tok.encode("a photo", add_special_tokens=False))
    en_ids = {i for i in en_ids if i < n_base}
    en_list = sorted(en_ids)
    print(f"english prompt vocab: {len(en_list)} tokens", flush=True)
    d_en = delta[en_list]
    print(f"  move of prompt tokens: median {d_en.median():.4f} mean {d_en.mean():.4f} "
          f"min {d_en.min():.4f} max {d_en.max():.4f}", flush=True)

    # tokens that actually differ a lot
    moved = (delta > 0.05).nonzero().flatten().tolist()
    print(f"tokens with ||dft||>0.05: {len(moved)}", flush=True)
    # show the most-moved text tokens
    top = torch.topk(delta, 30)
    print("most-moved tokens:")
    for i, v in zip(top.indices.tolist(), top.values.tolist()):
        if i >= lm.code_start:
            continue
        flag = "PROMPT" if i in en_ids else ""
        print(f"  {v:7.3f} {i:7d} {tok.convert_ids_to_tokens(i)!r:20} {flag}")

    def es_animal(n):
        s = es[n]
        for art in ("una ", "un "):
            if s.startswith(art):
                return s[len(art):]
        return s

    # content token ids: prompt tokens minus the shared function-word tokens
    template_en = set(tok.encode("a photo of a", add_special_tokens=False))
    template_es_ids = set()
    for s in ("una", "foto", "de", "un", "una foto de"):
        template_es_ids.update(tok.encode(s, add_special_tokens=False))
    print("template EN tokens", sorted(template_en), tok.convert_ids_to_tokens(sorted(template_en)))
    print("template ES token ids from pieces", sorted(template_es_ids),
          tok.convert_ids_to_tokens(sorted(template_es_ids)))

    def content_ids(text, skip):
        return [i for i in tok.encode(text, add_special_tokens=False) if i not in skip]

    print("\n=== per-class token overlap and base-space neighbors ===")
    # normalized base embeddings of english prompt tokens, for NN
    Eb_n = normed(Eb)
    en_index = torch.tensor(en_list)
    Eb_en = Eb_n[en_index]  # (M, D)

    # also animal-content tokens only (drop "a photo of a")
    animal_en_ids = []
    for n in label_names:
        prompt = lm.prompts[label_names.index(n)]
        animal_en_ids.extend(content_ids(prompt, template_en))
    animal_en_ids = sorted(set(i for i in animal_en_ids if i < n_base))
    print(f"english animal-content tokens: {len(animal_en_ids)}")
    an_index = torch.tensor(animal_en_ids)
    Eb_an = Eb_n[an_index]

    hits = {k: 0 for k in (1, 5, 10, 50)}
    n_tok = 0
    cosines = []
    es_only_moves = []
    examples = 0
    for n in dev:
        en_c = content_ids(lm.prompts[label_names.index(n)], template_en)
        es_c = content_ids(es_animal(n), set())
        # also tokens from the full spanish prompt that aren't template
        full = tok.encode(f"una foto de {es[n]}", add_special_tokens=False)
        es_only = [i for i in full if i not in en_ids and i not in template_es_ids]
        overlap = set(en_c) & set(tok.encode(f"una foto de {es[n]}", add_special_tokens=False))
        print(f"\n{n}")
        print(f"  EN {tok.convert_ids_to_tokens(en_c)}")
        print(f"  ES animal {es_animal(n)!r} {tok.convert_ids_to_tokens(es_c)}")
        print(f"  shared content ids: {tok.convert_ids_to_tokens(sorted(overlap))}")
        for tid in es_c:
            if tid >= n_base:
                continue
            es_only_moves.append(float(delta[tid]))
            v = Eb_n[tid]
            sims = Eb_an @ v
            order = torch.topk(sims, 5)
            neigh = [(tok.convert_ids_to_tokens(animal_en_ids[int(j)]), round(float(s), 3))
                     for j, s in zip(order.indices, order.values)]
            best = float(order.values[0])
            cosines.append(best)
            # recall: is any token of THIS class in top-k of this spanish token's neighbors?
            class_set = set(en_c)
            rank_hit = {}
            # compute rank of the best same-class token
            if class_set:
                class_pos = [animal_en_ids.index(i) for i in en_c if i in set(animal_en_ids)]
                if class_pos:
                    class_sims = sims[class_pos]
                    best_class = float(class_sims.max())
                    # rank among animal tokens
                    rank = int((sims > best_class).sum().item()) + 1
                else:
                    best_class, rank = float("nan"), 10**9
            else:
                best_class, rank = float("nan"), 10**9
            n_tok += 1
            for k in hits:
                if rank <= k:
                    hits[k] += 1
            if examples < 40:
                print(f"    {tok.convert_ids_to_tokens(tid)!r:15} move {float(delta[tid]):.4f}  "
                      f"bestNN {neigh[0]}  same-class cos {best_class:.3f} rank {rank}  top5 {neigh}")
                examples += 1
    print(f"\nSpanish animal tokens: {n_tok}")
    if cosines:
        c = torch.tensor(cosines)
        print(f"best animal-NN cosine: mean {c.mean():.3f} median {c.median():.3f} min {c.min():.3f}")
    if n_tok:
        print("recall of correct class in top-k of base-space NN:",
              {k: round(v / n_tok, 3) for k, v in hits.items()})
    if es_only_moves:
        m = torch.tensor(es_only_moves)
        print(f"move of ES animal tokens: mean {m.mean():.4f} max {m.max():.4f}")

    # language-direction from function-word pairs, in BASE space
    def tid(token):
        i = tok.convert_tokens_to_ids(token)
        return None if i is None or i == tok.unk_token_id else i

    pairs = [("Ġfoto", "Ġphoto"), ("Ġde", "Ġof"), ("Ġun", "Ġa"), ("Ġuna", "Ġa"),
             ("una", "a"), ("foto", "photo"), ("Ġel", "Ġthe"), ("Ġla", "Ġthe"),
             ("Ġrojo", "Ġred"), ("Ġazul", "Ġblue"), ("Ġverde", "Ġgreen"),
             ("Ġnegro", "Ġblack"), ("Ġblanco", "Ġwhite"), ("Ġgrande", "Ġbig"),
             ("Ġcasa", "Ġhouse"), ("Ġagua", "Ġwater"), ("Ġbueno", "Ġgood")]
    print("\n=== function / general pairs, base cosine and ft cosine ===")
    vecs_b, vecs_f = [], []
    for a, btok in pairs:
        ia, ib = tid(a), tid(btok)
        if ia is None or ib is None or ia >= n_base or ib >= n_base:
            print(f"  missing {a}({ia}) {btok}({ib})")
            continue
        cb = F.cosine_similarity(Eb[ia][None], Eb[ib][None]).item()
        cf = F.cosine_similarity(Ef[ia][None], Ef[ib][None]).item()
        print(f"  {a:12} -> {btok:12} base {cb:6.3f}  ft {cf:6.3f}  "
              f"move_src {float(delta[ia]):.4f} move_tgt {float(delta[ib]):.4f}")
        vecs_b.append(Eb[ia] - Eb[ib])
        vecs_f.append(Ef[ia] - Ef[ib])
    if len(vecs_b) >= 2:
        Bv = normed(torch.stack(vecs_b))
        gram = Bv @ Bv.T
        print(f"mean off-diag cosine of (src-tgt) in base: "
              f"{(gram.sum() - gram.diag().sum()).item() / (len(vecs_b) * (len(vecs_b) - 1)):.3f}")

    # ---------- losses ----------
    print("\nloading val images...", flush=True)
    by_class, codes_v0 = val_index(label_names)
    items = []
    for n in dev:
        for gi in by_class.get(label_names.index(n), [])[:PER_CLASS]:
            items.append((n, gi))
    gis = [gi for _, gi in items]
    print(f"images: {len(items)}", flush=True)

    def texts_for(kind):
        out = []
        for n, _ in items:
            if kind == "en":
                out.append(lm.prompts[label_names.index(n)])
            elif kind == "es":
                out.append(f"una foto de {es[n]}")
            elif kind == "uncond":
                out.append("a photo")
            elif kind == "picture":
                out.append(f"a picture of a {n}")
            elif kind == "the":
                out.append(f"a photo of the {n}")
            elif kind == "name":
                out.append(n)
            elif kind == "enT+esA":
                out.append(f"a photo of a {es_animal(n)}")
            elif kind == "esT+enA":
                out.append(f"una foto de un {n}")
            else:
                raise ValueError(kind)
        return out

    def report(tag, kind):
        loss = mean_loss(lm, texts_for(kind), gis, codes_v0)
        print(f"  {tag:28} {kind:10} {loss:.4f}", flush=True)
        return loss

    print("\n=== losses, untouched ===", flush=True)
    base_scores = {}
    for kind in ("en", "es", "uncond", "picture", "the", "name", "enT+esA", "esT+enA"):
        base_scores[kind] = report("untouched", kind)

    # explicit template copy
    tmpl_map = []
    for a, btok in (("una", "a"), ("Ġuna", "Ġa"), ("Ġun", "Ġa"), ("Ġfoto", "Ġphoto"),
                    ("Ġde", "Ġof"), ("un", "a"), ("foto", "photo"), ("de", "of")):
        ia, ib = tid(a), tid(btok)
        if ia is None or ib is None:
            print("skip pair", a, btok)
            continue
        if ia in en_ids:
            print(f"NOT editing {a} id {ia}: it occurs in an English training prompt")
            continue
        tmpl_map.append((ia, ib, a, btok))
    print("template map:", [(a, btok) for _, _, a, btok in tmpl_map])

    saved = E.detach().clone()

    def apply_pairs(pairs):
        with torch.no_grad():
            for ia, ib, *_ in pairs:
                E[ia].copy_(saved[ib])

    def restore():
        with torch.no_grad():
            E.copy_(saved)

    print("\n=== template-token copy ===", flush=True)
    apply_pairs(tmpl_map)
    report("tmpl copy", "es")
    report("tmpl copy", "esT+enA")
    report("tmpl copy", "en")
    report("tmpl copy", "uncond")
    restore()

    # oracle: template copy + each ES-only animal token gets the mean of its class's EN content embeddings
    print("\n=== oracle animal copy + template (dev ceiling, not general) ===", flush=True)
    # token -> list of target vectors (may conflict)
    buckets = {}
    for n in dev:
        en_c = [i for i in content_ids(lm.prompts[label_names.index(n)], template_en) if i < n_base]
        if not en_c:
            continue
        target = saved[en_c].mean(0)
        full = tok.encode(f"una foto de {es[n]}", add_special_tokens=False)
        for i in full:
            if i in en_ids or i in {ia for ia, *_ in tmpl_map}:
                continue
            buckets.setdefault(i, []).append(target)
    print(f"oracle tokens: {len(buckets)}")
    apply_pairs(tmpl_map)
    with torch.no_grad():
        for i, vs in buckets.items():
            E[i].copy_(torch.stack(vs).mean(0))
    report("oracle+tmpl", "es")
    report("oracle+tmpl", "en")
    restore()

    # reverse NN: for every english animal-content token, copy its FT embedding onto
    # base-space neighbors outside the english prompt vocab, if cosine >= thresh
    print("\n=== reverse NN from english animal tokens (base geometry) ===", flush=True)
    # sims: for each outside token, max cosine to any animal token and which
    outside = [i for i in range(n_base) if i not in en_ids]
    # compute in chunks against animal tokens. We only NEED neighbors above a cosine floor.
    # Do it as Eb_an @ Eb_n[outside].T which is (M, n_out). M~700, n_out~150k. 
    # (700, 896) @ (896, 150000) = (700, 150000) ~ 400MB. OK in chunks over outside.
    best_cos = torch.full((n_base,), -1.0)
    best_j = torch.full((n_base,), -1, dtype=torch.long)
    step = 8192
    out_t = torch.tensor(outside)
    for s in range(0, len(out_t), step):
        sl = out_t[s:s + step]
        sims = Eb_an @ Eb_n[sl].T  # (M, step)
        val, idx = sims.max(0)
        best_cos[sl] = val
        best_j[sl] = idx
    # how this treats dev spanish animal tokens
    print("dev ES animal tokens under reverse NN:")
    for n in dev:
        es_c = content_ids(es_animal(n), set())
        for tid in es_c:
            if tid >= n_base or tid in en_ids:
                continue
            j = int(best_j[tid])
            src = animal_en_ids[j] if j >= 0 else None
            print(f"  {n:20} {tok.convert_ids_to_tokens(tid)!r:15} -> "
                  f"{tok.convert_ids_to_tokens(src)!r:15} cos {float(best_cos[tid]):.3f}")

    for thresh in (0.45, 0.55, 0.65, 0.75):
        n_edit = int((best_cos >= thresh).sum().item())
        print(f"\nthresh {thresh}: would edit {n_edit} tokens", flush=True)
        apply_pairs(tmpl_map)  # template always, even if below thresh
        with torch.no_grad():
            sel = (best_cos >= thresh).nonzero().flatten()
            for i in sel.tolist():
                if i in {ia for ia, *_ in tmpl_map}:
                    continue
                src = animal_en_ids[int(best_j[i])]
                E[i].copy_(saved[src])
        report(f"revNN@{thresh}+tmpl", "es")
        report(f"revNN@{thresh}+tmpl", "en")
        restore()

    print("\ndone", flush=True)


if __name__ == "__main__":
    main()
