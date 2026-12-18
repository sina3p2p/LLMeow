"""Is the base-model held-out R^2 stable, or one lucky split?"""
import ast
import json
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def animal(phrase):
    for art in ("una ", "un "):
        if phrase.startswith(art):
            return phrase[len(art):]
    return phrase


def r2(X, Y, k, seed):
    n = X.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    mid = n // 2
    fit, ev = perm[:mid], perm[mid:]
    xm, ym = X[fit].mean(0), Y[fit].mean(0)
    Xf, Yf = X[fit] - xm, Y[fit] - ym
    Xe, Ye = X[ev] - xm, Y[ev] - ym
    _, _, Vh = torch.linalg.svd(Xf, full_matrices=False)
    kk = min(k, Vh.shape[0])
    W = torch.linalg.lstsq(Xf @ Vh[:kk].T, Yf).solution
    pred = (Xe @ Vh[:kk].T) @ W
    ss_res = (Ye - pred).pow(2).sum()
    ss_tot = Ye.pow(2).sum().clamp(min=1e-8)
    return float(1 - ss_res / ss_tot)


@torch.no_grad()
def last_h(model, tok, texts, device):
    enc = [tok.encode(t, add_special_tokens=False) for t in texts]
    width = max(len(e) for e in enc)
    pad = tok.eos_token_id
    ids = torch.full((len(enc), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for j, e in enumerate(enc):
        ids[j, width - len(e):] = torch.tensor(e, device=device)
        mask[j, width - len(e):] = 1
    out = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
    return torch.stack([h[:, -1, :].float().cpu() for h in out.hidden_states])


def main():
    cfg = json.load(open(f"{RUN}/run_config.json"))
    es = dev_es(cfg["label_names"])
    dev = list(es)
    device = "mps"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa").to(device).eval()
    H_en = last_h(model, tok, dev, device)
    H_es = last_h(model, tok, [animal(es[n]) for n in dev], device)
    print("name-only held-out R^2, mean over 20 seeds")
    for layer in (8, 12, 16):
        for k in (2, 4, 8):
            vals = [r2(H_es[layer], H_en[layer], k, s) for s in range(20)]
            t = torch.tensor(vals)
            print(f"  layer {layer:2d} k={k}  mean {t.mean():+.3f}  std {t.std():.3f}  "
                  f"min {t.min():+.3f}  max {t.max():+.3f}")


if __name__ == "__main__":
    main()
