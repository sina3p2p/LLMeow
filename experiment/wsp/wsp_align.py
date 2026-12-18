"""Does the base model align Spanish and English animal prompts, and can a
few dev-only examples teach it the caption phrasing? Dev names only.
"""
import ast
import json
import random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

RUN = "runs/imnet_animals_2d"
BASE_ID = "Qwen/Qwen2.5-0.5B"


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


def norm_s(s):
    for a, b in (("á", "a"), ("é", "e"), ("í", "i"), ("ó", "o"), ("ú", "u"), ("ñ", "n"), ("ü", "u")):
        s = s.replace(a, b)
    return s.lower()


def content_words(phrase):
    return [w for w in norm_s(phrase).split() if w not in ("un", "una", "el", "la", "de", "del")]


@torch.no_grad()
def greedy_batch(model, tok, prompts, n_new, device):
    enc = [tok.encode(p, add_special_tokens=False) for p in prompts]
    width = max(len(e) for e in enc)
    pad = tok.eos_token_id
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
        mask = torch.cat([mask, torch.ones(len(enc), 1, dtype=mask.dtype, device=device)], 1)
        for i, t in enumerate(nxt.tolist()):
            outs[i].append(t)
    return [tok.decode(o) for o in outs]


@torch.no_grad()
def hiddens(model, tok, texts, device, batch=16):
    """Last-token hidden state at every layer. Texts are not padded on the right;
    we left-pad and read the final position."""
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
    return torch.cat(chunks, 1)  # (L+1, N, D)


def proto_acc(q, p):
    q = F.normalize(q, dim=-1)
    p = F.normalize(p, dim=-1)
    return (q @ p.T).argmax(-1).eq(torch.arange(len(q))).float().mean().item()


def heldout_r2(X, Y, k=8, seed=0):
    n = X.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    mid = n // 2
    fit, ev = perm[:mid], perm[mid:]
    xm, ym = X[fit].mean(0), Y[fit].mean(0)
    Xf, Yf = X[fit] - xm, Y[fit] - ym
    Xe, Ye = X[ev] - xm, Y[ev] - ym
    _, _, Vh = torch.linalg.svd(Xf, full_matrices=False)
    kk = min(k, Vh.shape[0])
    Vk = Vh[:kk].T
    W = torch.linalg.lstsq(Xf @ Vk, Yf).solution
    pred = (Xe @ Vk) @ W
    ss_res = (Ye - pred).pow(2).sum()
    ss_tot = Ye.pow(2).sum().clamp(min=1e-8)
    return (1 - ss_res / ss_tot).item()


def main():
    cfg = json.load(open(f"{RUN}/run_config.json"))
    label_names = cfg["label_names"]
    es = dev_es(label_names)
    dev = list(es)
    device = "mps"
    print("loading base...", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_ID, torch_dtype=torch.float32, attn_implementation="sdpa").to(device).eval()

    # ----- few-shot translation, shots are a fixed dev subset, score the rest -----
    shots = ["zebra", "bee", "gorilla", "red fox", "timber wolf", "goldfish",
             "African elephant", "scorpion"]
    shots = [s for s in shots if s in es]
    held = [n for n in dev if n not in shots]
    exemplars = "\n".join(f"a photo of a {n}\nuna foto de {es[n]}" for n in shots)
    prompts = [exemplars + f"\na photo of a {n}\nuna foto de" for n in held]
    print(f"\nfew-shot with {len(shots)} dev exemplars, scoring {len(held)} held-out dev", flush=True)
    outs = greedy_batch(model, tok, prompts, n_new=8, device=device)
    hit = soft = 0
    for n, text in zip(held, outs):
        words = content_words(es[n])
        norm = norm_s(text)
        ok = all(w in norm for w in words)
        so = any(w in norm for w in words)
        hit += int(ok)
        soft += int(so)
        print(f"  {n:22} target {es[n]!r:28} got {text!r:40} {'OK' if ok else ('soft' if so else 'MISS')}")
    print(f"held-out exact {hit}/{len(held)}  soft {soft}/{len(held)}")

    # one-shot and four-shot ablations on the same held-out list (first k shots)
    for k in (1, 4):
        exemplars = "\n".join(f"a photo of a {n}\nuna foto de {es[n]}" for n in shots[:k])
        prompts = [exemplars + f"\na photo of a {n}\nuna foto de" for n in held]
        outs = greedy_batch(model, tok, prompts, n_new=8, device=device)
        hit = sum(all(w in norm_s(text) for w in content_words(es[n])) for n, text in zip(held, outs))
        print(f"{k}-shot held-out exact {hit}/{len(held)}", flush=True)

    # ----- representation alignment of the full caption -----
    en_texts = [f"a photo of a {n}" for n in dev]
    es_texts = [f"una foto de {es[n]}" for n in dev]
    print("\ncollecting base hidden states...", flush=True)
    H_en = hiddens(model, tok, en_texts, device)
    H_es = hiddens(model, tok, es_texts, device)
    print(f"shape {tuple(H_en.shape)}")
    print(f"{'layer':>5} {'proto':>6} {'ccos':>7} {'r2k4':>7} {'r2k8':>7} {'rms es/en':>10}")
    for layer in range(H_en.shape[0]):
        a, b = H_en[layer], H_es[layer]
        ac = a - a.mean(0)
        bc = b - b.mean(0)
        ccos = F.cosine_similarity(ac, bc).mean().item()
        print(f"{layer:5d} {proto_acc(b, a):6.2f} {ccos:7.3f} {heldout_r2(b, a, 4):7.2f} "
              f"{heldout_r2(b, a, 8):7.2f} {bc.norm(dim=-1).mean().item() / ac.norm(dim=-1).mean().clamp(min=1e-6).item():10.3f}")

    # name-only, no template, last token
    print("\nname only (last token):")
    N_en = hiddens(model, tok, dev, device)
    N_es = hiddens(model, tok, [content_words(es[n]) and es[n].split()[-1] or es[n] for n in dev], device)
    # use the animal phrase without the article
    def animal(n):
        s = es[n]
        for art in ("una ", "un "):
            if s.startswith(art):
                return s[len(art):]
        return s
    N_es = hiddens(model, tok, [animal(n) for n in dev], device)
    print(f"{'layer':>5} {'proto':>6} {'ccos':>7} {'r2k4':>7} {'r2k8':>7}")
    for layer in (0, 1, 2, 4, 6, 8, 12, 16, 20, 23, N_en.shape[0] - 1):
        a, b = N_en[layer], N_es[layer]
        print(f"{layer:5d} {proto_acc(b, a):6.2f} {F.cosine_similarity(a - a.mean(0), b - b.mean(0)).mean().item():7.3f} "
              f"{heldout_r2(b, a, 4):7.2f} {heldout_r2(b, a, 8):7.2f}")


if __name__ == "__main__":
    main()
