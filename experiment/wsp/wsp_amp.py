"""Amplify the component of non-English token embeddings that lies in the
English class subspace. English prompt rows are untouched, so English loss
cannot change. Template tokens are copied exactly.
"""
import ast
import json
import random

import torch
import torch.nn.functional as F

from image_lm import ImageLM
from wsp_probe import mean_loss, val_index

RUN = "runs/imnet_animals_2d"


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


def main():
    cfg = json.load(open(f"{RUN}/run_config.json"))
    label_names = cfg["label_names"]
    es = dev_es(label_names)
    dev = list(es)
    print("loading...", flush=True)
    lm = ImageLM.load(RUN)
    lm.model.eval()
    tok = lm.tokenizer
    E = lm.model.get_input_embeddings().weight
    saved = E.detach().float().cpu()

    template_ids = set(tok.encode("a photo of a", add_special_tokens=False))
    en_ids = set()
    for p in lm.prompts:
        en_ids.update(tok.encode(p, add_special_tokens=False))

    # class subspace from finetuned content-token means, top components
    means = []
    for ci in range(len(label_names)):
        ids = [i for i in tok.encode(lm.prompts[ci], add_special_tokens=False) if i not in template_ids]
        means.append(saved[ids].mean(0) if ids else saved[0])
    M = torch.stack(means)
    Mc = M - M.mean(0)
    # economy SVD
    _, S, Vh = torch.linalg.svd(Mc, full_matrices=False)
    energy = S.pow(2).cumsum(0) / S.pow(2).sum()
    print("class-subspace cumulative energy", [round(float(energy[i]), 3) for i in (3, 7, 15, 31, 63)])

    # tokens we are allowed to move
    movable = [i for i in range(lm.code_start) if i not in en_ids]

    pairs = (("una", "a"), ("Ġuna", "Ġa"), ("Ġun", "Ġa"), ("un", "a"),
             ("Ġfoto", "Ġphoto"), ("foto", "photo"), ("Ġde", "Ġof"), ("de", "of"))
    tmpl = []
    for a, b in pairs:
        ia, ib = tok.convert_tokens_to_ids(a), tok.convert_tokens_to_ids(b)
        if ia is not None and ia not in en_ids and ia < lm.code_start:
            tmpl.append((ia, ib))

    by_class, codes = val_index(label_names)
    items = []
    for n in dev:
        for gi in by_class.get(label_names.index(n), [])[:2]:
            items.append((n, gi))
    gis = [gi for _, gi in items]
    texts_en = [lm.prompts[label_names.index(n)] for n, _ in items]
    texts_es = [f"una foto de {es[n]}" for n, _ in items]
    texts_un = ["a photo"] * len(items)

    def apply(k, scale, also_snap=False, snap_cos=0.55):
        U = Vh[:k]  # (k, D)
        with torch.no_grad():
            E.copy_(saved.to(E.device))
            rows = saved[movable]  # (N, D)
            proj = (rows @ U.T) @ U
            updated = rows + (scale - 1.0) * proj
            if also_snap:
                # snap to nearest class mean when cosine in the subspace is high
                pc = F.normalize(M @ U.T, dim=-1)  # (C, k)
                rc = F.normalize(rows @ U.T, dim=-1)
                sims = rc @ pc.T
                best_v, best_i = sims.max(-1)
                for n, i in enumerate(movable):
                    if float(best_v[n]) >= snap_cos:
                        updated[n] = M[int(best_i[n])]
            E[movable] = updated.to(E.device)
            for ia, ib in tmpl:
                E[ia].copy_(saved[ib].to(E.device))

    def report(tag):
        en = mean_loss(lm, texts_en, gis, codes)
        esl = mean_loss(lm, texts_es, gis, codes)
        un = mean_loss(lm, texts_un, gis, codes)
        steer = 100 * (un - esl) / max(un - en, 1e-9)
        print(f"{tag:28} en {en:.4f} es {esl:.4f} un {un:.4f} steer {steer:7.1f}%", flush=True)

    print("\n=== amplify class subspace on non-English rows ===", flush=True)
    for k in (8, 16, 32):
        for scale in (2.0, 4.0, 8.0):
            apply(k, scale)
            report(f"k={k} scale={scale}")
    print("\n=== snap when subspace cosine is high ===", flush=True)
    for k, cos in ((16, 0.45), (16, 0.6), (32, 0.5), (64, 0.45)):
        apply(k, 1.0, also_snap=True, snap_cos=cos)
        report(f"snap k={k} cos={cos}")


if __name__ == "__main__":
    main()
