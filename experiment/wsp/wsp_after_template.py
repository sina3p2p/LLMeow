"""After the template-token embedding copy, does class identity show up
at any layer? Also tests whether Spanish base embeddings align with the
direction each English class was moved by fine-tuning.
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


def heldout_r2(X, Y, k=6):
    n = X.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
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
    return (1 - ss_res / ss_tot).item()


def proto(q, p):
    qn = F.normalize(q, dim=-1)
    pn = F.normalize(p, dim=-1)
    return (qn @ pn.T).argmax(-1).eq(torch.arange(len(q))).float().mean().item()


def main():
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    label_names = cfg["label_names"]
    es = dev_es(label_names)
    dev = list(es)
    lm = ImageLM.load("runs/imnet_animals_2d")
    lm.model.eval()
    tok = lm.tokenizer
    E = lm.model.get_input_embeddings().weight
    saved = E.detach().clone()
    en_ids = set()
    for p in lm.prompts:
        en_ids.update(tok.encode(p, add_special_tokens=False))
    pairs = (("una", "a"), ("Ġuna", "Ġa"), ("Ġun", "Ġa"), ("un", "a"),
             ("Ġfoto", "Ġphoto"), ("foto", "photo"), ("Ġde", "Ġof"), ("de", "of"))
    with torch.no_grad():
        for a, b in pairs:
            ia, ib = tok.convert_tokens_to_ids(a), tok.convert_tokens_to_ids(b)
            if ia is None or ib is None or ia in en_ids or ia >= lm.code_start:
                continue
            E[ia].copy_(saved[ib])

    en_texts = [lm.prompts[label_names.index(n)] for n in dev]
    es_texts = [f"una foto de {es[n]}" for n in dev]
    un_texts = ["a photo"] * len(dev)

    @torch.no_grad()
    def collect(texts, batch=24):
        chunks = []
        for i in range(0, len(texts), batch):
            pids, pmask = lm.encode_texts(texts[i:i + batch])
            ids, mask, pos = lm.build_inputs(None, prompt_ids=pids, prompt_mask=pmask)
            out = lm.model.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                                 output_hidden_states=True)
            chunks.append(torch.stack([h[:, -1, :].float().cpu() for h in out.hidden_states]))
        return torch.cat(chunks, 1)

    print("collecting...", flush=True)
    Hen, Hes, Hun = collect(en_texts), collect(es_texts), collect(un_texts)
    print(f"{'L':>3} {'proto':>6} {'ccos':>7} {'r2':>7} {'||es-un||':>9} {'||en-un||':>9}")
    for layer in range(Hen.shape[0]):
        es, en, un = Hes[layer], Hen[layer], Hun[layer]
        # uncond is identical across the batch only if the prompt is identical — it is
        d_es = (es - un).norm(dim=-1).mean().item()
        d_en = (en - un).norm(dim=-1).mean().item()
        print(f"{layer:3d} {proto(es, en):6.2f} {F.cosine_similarity(es-es.mean(0), en-en.mean(0)).mean().item():7.3f} "
              f"{heldout_r2(es, en):7.2f} {d_es:9.3f} {d_en:9.3f}")

    # restore embeddings for the subspace test on base/ft static vectors
    with torch.no_grad():
        E.copy_(saved)

    with safe_open(BASE, framework="pt") as f:
        Eb = f.get_tensor("model.embed_tokens.weight").float()
    Eft = saved.float().cpu()
    template_ids = set(tok.encode("a photo of a", add_special_tokens=False))
    deltas = []
    for ci in range(len(label_names)):
        ids = [i for i in tok.encode(lm.prompts[ci], add_special_tokens=False)
               if i not in template_ids and i < Eb.shape[0]]
        if not ids:
            deltas.append(torch.zeros(Eb.shape[1]))
        else:
            deltas.append((Eft[ids] - Eb[ids]).mean(0))
    deltas = torch.stack(deltas)  # (C, D)
    # normalize
    dn = F.normalize(deltas, dim=-1)
    print("\nalignment of spanish animal-token mean with class delta direction:")
    hits1 = hits5 = 0
    for n in dev:
        ids = tok.encode(animal(es[n]), add_special_tokens=False)
        ids = [i for i in ids if i < Eb.shape[0]]
        v = F.normalize(Eb[ids].mean(0), dim=0)
        sims = dn @ v
        top = torch.topk(sims, 5)
        ci = label_names.index(n)
        rank = int((sims > sims[ci]).sum().item()) + 1
        hits1 += rank == 1
        hits5 += rank <= 5
        if rank <= 5:
            print(f"  {n:22} rank {rank:3d} cos {float(sims[ci]):.3f} top {[label_names[i] for i in top.indices]}")
    print(f"top1 {hits1}/{len(dev)}  top5 {hits5}/{len(dev)}")


if __name__ == "__main__":
    main()
