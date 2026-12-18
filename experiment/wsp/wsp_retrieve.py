"""Held-out retrieval: does a linear map of base hidden states name the right animal?"""
import ast
import json
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

RUN = "runs/imnet_animals_2d"


def load_es():
    tree = ast.parse(open("wsp_eval.py").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("ES not found")


def animal(phrase):
    for art in ("una ", "un "):
        if phrase.startswith(art):
            return phrase[len(art):]
    return phrase


@torch.no_grad()
def last_h(model, tok, texts, device, layer):
    enc = [tok.encode(t, add_special_tokens=False) for t in texts]
    width = max(len(e) for e in enc)
    pad = tok.eos_token_id
    ids = torch.full((len(enc), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for j, e in enumerate(enc):
        ids[j, width - len(e):] = torch.tensor(e, device=device)
        mask[j, width - len(e):] = 1
    out = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
    return out.hidden_states[layer][:, -1, :].float().cpu()


def retrieval(X, Y, classes_fit, classes_ev, k, seed, Y_gallery=None):
    """Map X->Y on classes_fit. For classes_ev, nearest gallery row. Returns top1, top5."""
    g = torch.Generator().manual_seed(seed)
    # classes_fit / classes_ev are index tensors
    xm, ym = X[classes_fit].mean(0), Y[classes_fit].mean(0)
    Xf, Yf = X[classes_fit] - xm, Y[classes_fit] - ym
    _, _, Vh = torch.linalg.svd(Xf, full_matrices=False)
    kk = min(k, Vh.shape[0])
    W = torch.linalg.lstsq(Xf @ Vh[:kk].T, Yf).solution
    Xe = X[classes_ev] - xm
    pred = (Xe @ Vh[:kk].T) @ W + ym
    gallery = Y if Y_gallery is None else Y_gallery
    # cosine
    pn = pred / pred.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    gn = gallery / gallery.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    sim = pn @ gn.T
    top = sim.topk(5, dim=-1).indices
    # if gallery is Y (same index space), correct index is classes_ev
    if Y_gallery is None:
        correct = classes_ev.unsqueeze(1)
    else:
        correct = classes_ev.unsqueeze(1)  # gallery aligned with Y
    hit1 = (top[:, :1] == correct).any(-1).float().mean()
    hit5 = (top == correct).any(-1).float().mean()
    return float(hit1), float(hit5)


def main():
    cfg = json.load(open(f"{RUN}/run_config.json"))
    names = cfg["label_names"]
    es_all = load_es()
    named = [n for n in es_all if n in names]
    rng = random.Random(0)
    rng.shuffle(named)
    dev = sorted(named[:len(named) // 2])
    print(f"dev {len(dev)}")
    device = "mps"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa").to(device).eval()

    en_names = dev
    es_names = [animal(es_all[n]) for n in dev]
    en_full = [f"a photo of a {n}" for n in dev]
    es_full = [f"una foto de {es_all[n]}" for n in dev]

    for label, en_txt, es_txt in (
        ("name", en_names, es_names),
        ("full", en_full, es_full),
    ):
        print(f"\n== {label} ==")
        for layer in (8, 12, 16):
            H_en = last_h(model, tok, en_txt, device, layer)
            H_es = last_h(model, tok, es_txt, device, layer)
            accs = []
            for k in (4, 8):
                hits = []
                for seed in range(20):
                    perm = torch.randperm(len(dev), generator=torch.Generator().manual_seed(seed))
                    mid = len(dev) // 2
                    h1, h5 = retrieval(H_es, H_en, perm[:mid], perm[mid:], k, seed)
                    hits.append((h1, h5))
                t1 = torch.tensor([a for a, _ in hits])
                t5 = torch.tensor([b for _, b in hits])
                print(f"  layer {layer:2d} k={k}  top1 {t1.mean():.2f}±{t1.std():.2f}  "
                      f"top5 {t5.mean():.2f}±{t5.std():.2f}")
            # unmapped cosine NN baseline
            pn = H_es / H_es.norm(dim=-1, keepdim=True)
            gn = H_en / H_en.norm(dim=-1, keepdim=True)
            nn = (pn @ gn.T).argmax(-1)
            base = (nn == torch.arange(len(dev))).float().mean()
            print(f"  layer {layer:2d} raw NN top1 {float(base):.2f}")


if __name__ == "__main__":
    main()
