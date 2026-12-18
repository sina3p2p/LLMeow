"""Class-specific nearest-neighbor embedding transfer, plus a cheap bag proxy
that tells us whether Spanish prompts now carry the English class vector.

Dev Spanish strings are used only to score the proxy. The edit rule itself
uses English class names and base-model geometry.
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


def normed(x):
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def main():
    cfg = json.load(open(f"{RUN}/run_config.json"))
    label_names = cfg["label_names"]
    es = dev_es(label_names)
    dev = list(es)
    print("loading model...", flush=True)
    lm = ImageLM.load(RUN)
    lm.model.eval()
    tok = lm.tokenizer
    E = lm.model.get_input_embeddings().weight.detach().float().cpu()
    with safe_open(BASE, framework="pt") as f:
        Eb = f.get_tensor("model.embed_tokens.weight").float()
    n_base = Eb.shape[0]
    code_start = lm.code_start
    print(f"code_start {code_start} base {n_base} ft {E.shape[0]}")

    template_ids = set(tok.encode("a photo of a", add_special_tokens=False))
    # token -> list of class indices
    owners = {}
    class_tokens = []
    for ci, name in enumerate(label_names):
        ids = [i for i in tok.encode(lm.prompts[ci], add_special_tokens=False) if i not in template_ids]
        class_tokens.append(ids)
        for i in ids:
            owners.setdefault(i, []).append(ci)
    unique = [i for i, cs in owners.items() if len(cs) == 1 and i < n_base]
    print(f"class-specific tokens: {len(unique)}  (of {len(owners)} content tokens)")
    uniq_class = torch.tensor([owners[i][0] for i in unique])
    Eb_u = normed(Eb[unique])  # (M, D)

    # nearest class-specific token for every text row below the image vocab
    print("nearest-neighbor pass...", flush=True)
    best_cos = torch.full((code_start,), -1.0)
    best_j = torch.full((code_start,), -1, dtype=torch.long)
    second = torch.full((code_start,), -1.0)
    step = 4096
    En = normed(Eb[:code_start])
    for s in range(0, code_start, step):
        sl = En[s:s + step]
        sims = Eb_u @ sl.T  # (M, step)
        val, idx = sims.max(0)
        # second best CLASS, not second token: mask out the winning class
        win_class = uniq_class[idx]
        # set sims of the winning class to -inf and take max again
        masked = sims.clone()
        for row in range(sims.shape[1]):
            masked[uniq_class == win_class[row], row] = -1e9
        val2 = masked.max(0).values
        best_cos[s:s + step] = val
        best_j[s:s + step] = idx
        second[s:s + step] = val2
    margin = best_cos - second

    # dev spanish tokens: would the rule pick the right class?
    def animal(n):
        s = es[n]
        for art in ("una ", "un "):
            if s.startswith(art):
                return s[len(art):]
        return s

    name_to_ci = {n: label_names.index(n) for n in dev}
    print("\nper dev-class best Spanish token under the NN rule:")
    for n in dev:
        ids = tok.encode(animal(n), add_special_tokens=False)
        ci = name_to_ci[n]
        print(f"  {n}")
        for i in ids:
            if i >= code_start:
                continue
            j = int(best_j[i])
            pred = int(uniq_class[j]) if j >= 0 else -1
            key = tok.convert_ids_to_tokens(unique[j]) if j >= 0 else "?"
            ok = "OK" if pred == ci else "  "
            print(f"    {ok} {tok.convert_ids_to_tokens(i)!r:12} -> {label_names[pred] if pred>=0 else '?':20} "
                  f"via {key!r:12} cos {float(best_cos[i]):.3f} margin {float(margin[i]):.3f}")

    # bag proxy
    en_ids = set()
    for p in lm.prompts:
        en_ids.update(tok.encode(p, add_special_tokens=False))

    def bags(Euse, extra_map=None):
        """Mean embedding of each dev prompt. extra_map: token id -> vector, overrides Euse."""
        be, bs = [], []
        for n in dev:
            ei = tok.encode(lm.prompts[name_to_ci[n]], add_special_tokens=False)
            si = tok.encode(f"una foto de {es[n]}", add_special_tokens=False)
            def vecs(ids):
                out = []
                for i in ids:
                    if extra_map is not None and i in extra_map:
                        out.append(extra_map[i])
                    else:
                        out.append(Euse[i])
                return torch.stack(out).mean(0)
            be.append(vecs(ei))
            bs.append(vecs(si))
        return torch.stack(be), torch.stack(bs)

    def proto(be, bs):
        q = F.normalize(bs, dim=-1)
        p = F.normalize(be, dim=-1)
        pred = (q @ p.T).argmax(-1)
        return (pred == torch.arange(len(be))).float().mean().item(), F.cosine_similarity(q, p).mean().item()

    # class means from the FINETUNED embeddings
    class_mean = []
    for ids in class_tokens:
        if ids:
            class_mean.append(E[ids].mean(0))
        else:
            class_mean.append(torch.zeros(E.shape[1]))
    class_mean = torch.stack(class_mean)

    tmpl_map = {}
    pairs = (("una", "a"), ("Ġuna", "Ġa"), ("Ġun", "Ġa"), ("un", "a"),
             ("Ġfoto", "Ġphoto"), ("foto", "photo"), ("Ġde", "Ġof"), ("de", "of"))
    for a, b in pairs:
        ia, ib = tok.convert_tokens_to_ids(a), tok.convert_tokens_to_ids(b)
        if ia is None or ib is None or ia in en_ids or ia >= code_start:
            continue
        tmpl_map[ia] = E[ib].clone()

    be, bs = bags(E)
    print(f"\nproxy untouched proto {proto(be, bs)}")
    be, bs = bags(E, tmpl_map)
    print(f"proxy template-only proto {proto(be, bs)}")

    # oracle map for reference: every non-english token in the dev spanish prompt gets its class mean
    oracle = dict(tmpl_map)
    for n in dev:
        ci = name_to_ci[n]
        for i in tok.encode(f"una foto de {es[n]}", add_special_tokens=False):
            if i in en_ids or i >= code_start or i in tmpl_map:
                continue
            oracle[i] = class_mean[ci]
    be, bs = bags(E, oracle)
    print(f"proxy oracle proto {proto(be, bs)}")

    def nn_map(thr, mar, use_margin=True):
        m = dict(tmpl_map)
        n_edit = 0
        for i in range(code_start):
            if i in en_ids or i in tmpl_map:
                continue
            if float(best_cos[i]) < thr:
                continue
            if use_margin and float(margin[i]) < mar:
                continue
            ci = int(uniq_class[int(best_j[i])])
            m[i] = class_mean[ci]
            n_edit += 1
        return m, n_edit

    print("\nproxy sweep (proto_acc, mean cosine to own class, n_edited):")
    cands = []
    for thr in (0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        for mar in (0.0, 0.02, 0.05, 0.10):
            m, n_edit = nn_map(thr, mar, use_margin=(mar > 0))
            be, bs = bags(E, m)
            acc, cos = proto(be, bs)
            print(f"  thr {thr:.2f} mar {mar:.2f}  edit {n_edit:6d}  proto {acc:.3f}  cos {cos:.3f}")
            cands.append((acc, cos, thr, mar, n_edit))

    # loss for the best few, plus template-only and oracle, on the real images
    cands.sort(reverse=True)
    print("\nbest proxy configs", cands[:5])

    # real loss
    from wsp_probe import val_index, mean_loss  # reuse
    by_class, codes = val_index(label_names)
    items = []
    for n in dev:
        for gi in by_class.get(label_names.index(n), [])[:2]:
            items.append((n, gi))
    gis = [gi for _, gi in items]
    texts_es = [f"una foto de {es[n]}" for n, _ in items]
    texts_en = [lm.prompts[label_names.index(n)] for n, _ in items]
    texts_un = ["a photo"] * len(items)

    weight = lm.model.get_input_embeddings().weight
    saved = weight.detach().clone()

    def apply_map(m):
        with torch.no_grad():
            weight.copy_(saved)
            for i, vec in m.items():
                weight[i].copy_(vec.to(weight.device))

    def report(tag, m):
        apply_map(m)
        es_l = mean_loss(lm, texts_es, gis, codes)
        en_l = mean_loss(lm, texts_en, gis, codes)
        un_l = mean_loss(lm, texts_un, gis, codes)
        steer = 100 * (un_l - es_l) / max(un_l - en_l, 1e-9)
        print(f"  {tag:22} en {en_l:.4f} es {es_l:.4f} un {un_l:.4f} steer {steer:7.1f}%", flush=True)
        with torch.no_grad():
            weight.copy_(saved)

    print("\n=== losses ===", flush=True)
    report("template", tmpl_map)
    report("oracle", oracle)
    # unique best plus a couple neighbors
    seen = set()
    for acc, cos, thr, mar, n_edit in cands[:4]:
        key = (thr, mar)
        if key in seen:
            continue
        seen.add(key)
        m, n_edit = nn_map(thr, mar, use_margin=(mar > 0))
        report(f"nn {thr:.2f}/{mar:.2f} n={n_edit}", m)


if __name__ == "__main__":
    main()
