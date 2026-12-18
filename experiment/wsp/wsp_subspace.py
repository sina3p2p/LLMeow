"""Remove the dominant embedding components and see if Spanish animal names
then land on the right English class. Dev strings are only used for scoring.
"""
import ast
import json
import random

import torch
import torch.nn.functional as F
from safetensors import safe_open

from image_lm import ImageLM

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


def animal(phrase):
    for art in ("una ", "un "):
        if phrase.startswith(art):
            return phrase[len(art):]
    return phrase


def main():
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    label_names = cfg["label_names"]
    es = dev_es(label_names)
    dev = list(es)
    print("loading embeddings...", flush=True)
    lm = ImageLM.load("runs/imnet_animals_2d")
    tok = lm.tokenizer
    Eft = lm.model.get_input_embeddings().weight.detach().float().cpu()
    with safe_open(BASE, framework="pt") as f:
        Eb = f.get_tensor("model.embed_tokens.weight").float()

    # dominant components of the base embedding, from a 20k random sample's covariance
    g = torch.Generator().manual_seed(0)
    sample = torch.randperm(lm.code_start, generator=g)[:20000]
    X = Eb[sample]
    X = X - X.mean(0)
    # economy SVD
    _, _, Vh = torch.linalg.svd(X, full_matrices=False)
    PCs = Vh  # (k, D), rows are components
    print("top PC energy", (Vh[:10] ** 2).sum(-1)[:10])  # not energy; just print shape
    print("PCs", tuple(PCs.shape))

    template_ids = set(tok.encode("a photo of a", add_special_tokens=False))
    en_means_b = []
    en_means_f = []
    for ci, name in enumerate(label_names):
        ids = [i for i in tok.encode(lm.prompts[ci], add_special_tokens=False) if i not in template_ids]
        en_means_b.append(Eb[ids].mean(0) if ids else torch.zeros(Eb.shape[1]))
        en_means_f.append(Eft[ids].mean(0) if ids else torch.zeros(Eft.shape[1]))
    en_means_b = torch.stack(en_means_b)
    en_means_f = torch.stack(en_means_f)
    dev_idx = [label_names.index(n) for n in dev]

    def strip(Z, k):
        if k == 0:
            return Z
        U = PCs[:k]  # (k, D)
        return Z - (Z @ U.T) @ U

    def acc(Sb, k):
        # Sb: (n_dev, D) base-space spanish bags
        q = strip(Sb, k)
        p = strip(en_means_b, k)
        q = F.normalize(q, dim=-1)
        p = F.normalize(p, dim=-1)
        # only score against all classes, prediction index compared to dev_idx
        pred = (q @ p.T).argmax(-1)
        return (pred == torch.tensor(dev_idx)).float().mean().item()

    es_bags = []
    for n in dev:
        ids = tok.encode(animal(es[n]), add_special_tokens=False)
        es_bags.append(Eb[ids].mean(0))
    es_bags = torch.stack(es_bags)

    print("\nbase-space bag NN accuracy after removing top-k PCs (all classes as candidates):")
    for k in (0, 1, 2, 3, 5, 8, 12, 20, 40):
        print(f"  k={k:3d}  acc {acc(es_bags, k):.3f}")

    # also ft space
    es_bags_f = []
    for n in dev:
        ids = tok.encode(animal(es[n]), add_special_tokens=False)
        es_bags_f.append(Eft[ids].mean(0))
    es_bags_f = torch.stack(es_bags_f)
    # PCs of ft space
    Xf = Eft[sample]
    Xf = Xf - Xf.mean(0)
    _, _, Vhf = torch.linalg.svd(Xf, full_matrices=False)

    def acc_ft(k):
        U = Vhf[:k] if k else None
        q = es_bags_f if U is None else es_bags_f - (es_bags_f @ U.T) @ U
        p = en_means_f if U is None else en_means_f - (en_means_f @ U.T) @ U
        q = F.normalize(q, dim=-1)
        p = F.normalize(p, dim=-1)
        pred = (q @ p.T).argmax(-1)
        return (pred == torch.tensor(dev_idx)).float().mean().item()

    print("\nft-space bag NN accuracy:")
    for k in (0, 1, 2, 5, 10, 20):
        print(f"  k={k:3d}  acc {acc_ft(k):.3f}")

    # string-similarity baseline: for each dev spanish token, nearest english
    # class-specific token by normalized edit distance of the decoded strings
    print("\nstring similarity of tokens (diagnostic):")
    # build keys: unique class tokens with their string
    owners = {}
    for ci, name in enumerate(label_names):
        ids = [i for i in tok.encode(lm.prompts[ci], add_special_tokens=False) if i not in template_ids]
        for i in ids:
            owners.setdefault(i, []).append(ci)
    unique = [i for i, cs in owners.items() if len(cs) == 1]
    keys = [(i, tok.convert_ids_to_tokens(i).replace("Ġ", "").lower(), owners[i][0]) for i in unique]
    # filter very short keys
    keys = [k for k in keys if len(k[1]) >= 4]
    print(f"string keys length>=4: {len(keys)}")

    def edist(a, b):
        # levenshtein, small strings
        if abs(len(a) - len(b)) > 4:
            return 99
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]

    hit = 0
    ntok = 0
    for n in dev:
        ids = tok.encode(animal(es[n]), add_special_tokens=False)
        ci = label_names.index(n)
        best = None
        for i in ids:
            s = tok.convert_ids_to_tokens(i).replace("Ġ", "").replace("Ã³", "o").replace("Ã¡", "a").lower()
            if len(s) < 3:
                continue
            ntok += 1
            # nearest key
            ranked = sorted(keys, key=lambda k: edist(s, k[1]))[:1]
            dist, pred, key = ranked[0][0] and edist(s, ranked[0][1]), ranked[0][2], ranked[0][1]
            dist = edist(s, key)
            ok = pred == ci and dist <= 2
            hit += int(ok)
            if ok or dist <= 2:
                print(f"  {n:20} {s!r:12} ~ {key!r:12} dist {dist} class {label_names[pred]} {'OK' if pred==ci else ''}")
    print(f"token hits with dist<=2 and right class: {hit}/{ntok}")


if __name__ == "__main__":
    main()
