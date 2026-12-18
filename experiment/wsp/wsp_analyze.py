"""Where does class information live, and where do Spanish prompts lose it?

Dev classes only. Does not read wsp_baseline_*.json and does not use test-split
Spanish names. Prints a geometry report; edits nothing.
"""
import ast
import json
import random

import torch
import torch.nn.functional as F

from image_lm import ImageLM

RUN = "runs/imnet_animals_2d"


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
    half = len(named) // 2
    return sorted(named[:half])


def animal_tokens(tokenizer, prompt, prefix):
    """Token ids of the part of `prompt` after the shared template `prefix`, if the
    prefix tokenization is a stable BPE prefix. Returns None if it is not."""
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    pre = tokenizer.encode(prefix, add_special_tokens=False)
    if ids[:len(pre)] == pre:
        return ids[len(pre):]
    return None


@torch.no_grad()
def collect(lm, texts, batch=64):
    """Hidden state at IMG_START and mean over non-pad prompt tokens, every layer.
    Returns img (L+1, N, D), pooled (L+1, N, D)."""
    imgs, pools = [], []
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        pids, pmask = lm.encode_texts(chunk)
        ids, mask, pos = lm.build_inputs(None, prompt_ids=pids, prompt_mask=pmask)
        out = lm.model.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                             output_hidden_states=True)
        # prompt tokens sit before the final IMG_START column
        pmask_f = pmask.float()[:, :, None]
        for h in out.hidden_states:
            hf = h.float()
            imgs.append(hf[:, -1, :])
            pooled = (hf[:, :-1, :] * pmask_f).sum(1) / pmask_f.sum(1).clamp(min=1)
            pools.append(pooled)
    L1 = len(out.hidden_states)
    n = len(texts)
    img = torch.stack(imgs).reshape(n // batch + (1 if n % batch else 0), batch, L1, -1)
    # rebuild properly
    img = torch.zeros(L1, n, imgs[0].shape[-1])
    pool = torch.zeros_like(img)
    # re-loop stored? I appended in token-major order. Let's just not do this mess.
    raise RuntimeError("rewrite")


def main():
    es = load_es()
    cfg = json.load(open(f"{RUN}/run_config.json"))
    label_names = cfg["label_names"]
    dev = dev_names(es, label_names)
    print(f"dev classes ({len(dev)}): {', '.join(dev)}")

    lm = ImageLM.load(RUN)
    lm.model.eval()
    tok = lm.tokenizer
    name_to_i = {n: i for i, n in enumerate(label_names)}

    en_texts = [lm.prompts[name_to_i[n]] for n in dev]
    es_texts = [f"una foto de {es[n]}" for n in dev]
    un_texts = ["a photo"] * len(dev)
    pic_texts = [f"a picture of a {n}" for n in dev]
    the_texts = [f"a photo of the {n}" for n in dev]
    name_texts = list(dev)
    # ablations: english template + spanish animal, spanish template + english animal
    def es_animal(n):
        s = es[n]
        for art in ("una ", "un "):
            if s.startswith(art):
                return s[len(art):]
        return s
    en_tmpl_es = [f"a photo of a {es_animal(n)}" for n in dev]
    es_tmpl_en = [f"una foto de un {n}" for n in dev]

    print("\n--- tokenization (first 8 dev classes) ---")
    prefix_ok = 0
    for n, en, sp in list(zip(dev, en_texts, es_texts))[:8]:
        en_ids = tok.encode(en, add_special_tokens=False)
        es_ids = tok.encode(sp, add_special_tokens=False)
        print(f"EN {en}")
        print("  ", en_ids, tok.convert_ids_to_tokens(en_ids))
        print(f"ES {sp}")
        print("  ", es_ids, tok.convert_ids_to_tokens(es_ids))
        pre = tok.encode("a photo of a ", add_special_tokens=False)
        if en_ids[:len(pre)] == pre:
            prefix_ok += 1
    # prefix stability over all dev
    pre = tok.encode("a photo of a ", add_special_tokens=False)
    n_ok = sum(tok.encode(t, add_special_tokens=False)[:len(pre)] == pre for t in en_texts)
    es_pre = tok.encode("una foto de ", add_special_tokens=False)
    n_ok_es = sum(tok.encode(t, add_special_tokens=False)[:len(es_pre)] == es_pre for t in es_texts)
    print(f"english template is a BPE prefix for {n_ok}/{len(dev)} dev prompts")
    print(f"spanish template is a BPE prefix for {n_ok_es}/{len(dev)} dev prompts")
    print("template tokens EN", pre, tok.convert_ids_to_tokens(pre))
    print("template tokens ES", es_pre, tok.convert_ids_to_tokens(es_pre))

    variants = {
        "en": en_texts,
        "es": es_texts,
        "uncond": un_texts,
        "picture": pic_texts,
        "the": the_texts,
        "name": name_texts,
        "en_tmpl+es_animal": en_tmpl_es,
        "es_tmpl+en_animal": es_tmpl_en,
    }

    @torch.no_grad()
    def hiddens(texts, batch=48):
        chunks_img, chunks_pool = [], []
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            pids, pmask = lm.encode_texts(chunk)
            ids, mask, pos = lm.build_inputs(None, prompt_ids=pids, prompt_mask=pmask)
            out = lm.model.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                                 output_hidden_states=True)
            pm = pmask.float()[:, :, None]
            img = torch.stack([h[:, -1, :].float().cpu() for h in out.hidden_states])
            pool = torch.stack([
                ((h.float()[:, :-1, :] * pm).sum(1) / pm.sum(1).clamp(min=1)).cpu()
                for h in out.hidden_states
            ])
            chunks_img.append(img)
            chunks_pool.append(pool)
        return torch.cat(chunks_img, 1), torch.cat(chunks_pool, 1)  # (L+1, N, D)

    print("\ncollecting hidden states...")
    H, P = {}, {}
    for k, texts in variants.items():
        H[k], P[k] = hiddens(texts)
        print(f"  {k}: {tuple(H[k].shape)}")

    # all english training prompts, to estimate the "training sentence" cloud
    print("collecting all english training prompts...")
    H_all, _ = hiddens(list(lm.prompts), batch=64)
    H_other, _ = hiddens(
        ["hello world", "the capital of france", "I like pizza", "a red bicycle",
         "una casa grande", "el cielo es azul", "a photo of a car", "a photo of a house",
         "a picture of a car", "numbers uno dos tres", "good morning", "the end"],
        batch=16,
    )

    L1, N, D = H["en"].shape
    print(f"\nlayers+embed={L1}  n={N}  d={D}")

    def proto_acc(query, proto):
        q = F.normalize(query, dim=-1)
        p = F.normalize(proto, dim=-1)
        pred = (q @ p.T).argmax(-1)
        return (pred == torch.arange(query.shape[0])).float().mean().item()

    def centered_cos(a, b):
        a = a - a.mean(0)
        b = b - b.mean(0)
        return F.cosine_similarity(a, b).mean().item(), a.norm(dim=-1).mean().item(), b.norm(dim=-1).mean().item()

    def heldout_r2(X, Y, k, seed=0):
        n = X.shape[0]
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=g)
        mid = n // 2
        fit, ev = perm[:mid], perm[mid:]
        xm, ym = X[fit].mean(0), Y[fit].mean(0)
        Xf, Yf = X[fit] - xm, Y[fit] - ym
        Xe, Ye = X[ev] - xm, Y[ev] - ym
        _, _, Vh = torch.linalg.svd(Xf, full_matrices=False)
        Vk = Vh[:k].T
        W = torch.linalg.lstsq(Xf @ Vk, Yf).solution
        pred = (Xe @ Vk) @ W
        ss_res = (Ye - pred).pow(2).sum()
        ss_tot = (Ye - Ye.mean(0)).pow(2).sum().clamp(min=1e-8)
        # bias-only: predict 0 after centering (i.e. predict train mean)
        ss_bias = (Ye - Ye.mean(0)).pow(2).sum()  # same as ss_tot if we don't add test-mean
        # Use train-mean predictor residual, which is just Ye (Ye is already train-centered)
        ss_bias = Ye.pow(2).sum().clamp(min=1e-8)
        return (1 - ss_res / ss_bias).item(), (Ye.pow(2).sum() / Yf.pow(2).sum().clamp(min=1e-8)).item()

    print("\n=== IMG_START hidden state: prototype accuracy vs english (higher = class id is in the same place) ===")
    print(f"{'layer':>5} {'es':>6} {'pict':>6} {'the':>6} {'name':>6} {'enT+esA':>8} {'esT+enA':>8} {'uncond':>7} {'es cos':>7} {'es/en rms':>9} {'r2k4':>6} {'r2k8':>6}")
    for layer in range(L1):
        en = H["en"][layer]
        row = [f"{layer:5d}"]
        for key in ("es", "picture", "the", "name", "en_tmpl+es_animal", "es_tmpl+en_animal", "uncond"):
            row.append(f"{proto_acc(H[key][layer], en):6.2f}")
        cos, rms_e, rms_s = centered_cos(en, H["es"][layer])
        r2_4, _ = heldout_r2(H["es"][layer], en, k=4)
        r2_8, _ = heldout_r2(H["es"][layer], en, k=8)
        row.append(f"{cos:7.3f}")
        row.append(f"{rms_s / max(rms_e, 1e-8):9.3f}")
        row.append(f"{r2_4:6.2f}")
        row.append(f"{r2_8:6.2f}")
        print(" ".join(row))

    print("\n=== mean-pooled prompt tokens: prototype accuracy vs english ===")
    print(f"{'layer':>5} {'es':>6} {'pict':>6} {'the':>6} {'name':>6} {'enT+esA':>8} {'esT+enA':>8} {'es cos':>7} {'es/en rms':>9}")
    for layer in (0, 1, 2, 4, 6, 8, 12, 16, 20, 23, L1 - 1):
        en = P["en"][layer]
        row = [f"{layer:5d}"]
        for key in ("es", "picture", "the", "name", "en_tmpl+es_animal", "es_tmpl+en_animal"):
            row.append(f"{proto_acc(P[key][layer], en):6.2f}")
        cos, rms_e, rms_s = centered_cos(en, P["es"][layer])
        row.append(f"{cos:7.3f}")
        row.append(f"{rms_s / max(rms_e, 1e-8):9.3f}")
        print(" ".join(row))

    print("\n=== how constant is (english - spanish) across classes, at IMG_START? ===")
    print(f"{'layer':>5} {'frac_const':>10} {'||const||':>10} {'rms resid':>10} {'cos to uncond gap':>18}")
    for layer in range(L1):
        delta = H["en"][layer] - H["es"][layer]
        const = delta.mean(0)
        resid = delta - const
        frac = (const.pow(2).sum() / delta.pow(2).sum(1).mean().clamp(min=1e-8)).item()
        # direction from uncond to english-mean
        gap = H["en"][layer].mean(0) - H["uncond"][layer].mean(0)
        cos_g = F.cosine_similarity(const[None], gap[None]).item()
        print(f"{layer:5d} {frac:10.3f} {const.norm().item():10.3f} {resid.norm(dim=-1).mean().item():10.3f} {cos_g:18.3f}")

    print("\n=== training-sentence direction at IMG_START ===")
    print("projection of (h - uncond) onto (mean_train - mean_other). English prompts should be high.")
    for layer in (0, 1, 2, 4, 8, 12, 16, 20, 23, L1 - 1):
        mu_train = H_all[layer].mean(0)
        mu_other = H_other[layer].mean(0)
        mu_u = H["uncond"][layer].mean(0)
        d = mu_train - mu_other
        d = d / d.norm().clamp(min=1e-8)

        def proj(h):
            return ((h - mu_u) @ d).mean().item()

        print(f"layer {layer:2d}  train {proj(H_all[layer]):7.3f}  en {proj(H['en'][layer]):7.3f}  "
              f"es {proj(H['es'][layer]):7.3f}  picture {proj(H['picture'][layer]):7.3f}  "
              f"the {proj(H['the'][layer]):7.3f}  name {proj(H['name'][layer]):7.3f}  "
              f"enT+esA {proj(H['en_tmpl+es_animal'][layer]):7.3f}  "
              f"esT+enA {proj(H['es_tmpl+en_animal'][layer]):7.3f}  "
              f"uncond {proj(H['uncond'][layer]):7.3f}  other {proj(H_other[layer]):7.3f}")

    # embedding nearest neighbors for dev spanish content tokens
    E = lm.model.get_input_embeddings().weight.detach().float().cpu()
    text_rows = E[:lm.code_start]
    print("\n=== embedding neighbors of dev spanish animal-name tokens ===")
    # english content token ids per class
    en_content = {}
    es_content = {}
    for n, en, sp in zip(dev, en_texts, es_texts):
        en_content[n] = animal_tokens(tok, en, "a photo of a ")
        es_content[n] = animal_tokens(tok, sp, "una foto de ")
    shown = 0
    cos_to_en_animal = []
    for n in dev:
        ids = es_content[n]
        if not ids:
            print(f"  {n}: spanish animal is NOT a stable suffix of the template")
            continue
        for tid in ids:
            v = text_rows[tid]
            # skip function-word-ish very common tokens; still report
            sims = F.cosine_similarity(v[None], text_rows)
            sims[tid] = -1
            top = torch.topk(sims, 5)
            neigh = [(tok.convert_ids_to_tokens(int(i)), round(float(s), 3))
                     for i, s in zip(top.indices, top.values)]
            # cosine to each english content token of the SAME class, take the max
            en_ids = en_content[n] or []
            if en_ids:
                c = max(F.cosine_similarity(v[None], text_rows[i][None]).item() for i in en_ids)
                cos_to_en_animal.append(c)
            else:
                c = float("nan")
            if shown < 20:
                print(f"  {n:20} tok {tok.convert_ids_to_tokens(tid)!r:15} cos_to_own_en {c:6.3f}  neighbors {neigh}")
                shown += 1
    if cos_to_en_animal:
        t = torch.tensor(cos_to_en_animal)
        print(f"cosine of ES animal tokens to own EN animal tokens: "
              f"mean {t.mean():.3f}  min {t.min():.3f}  max {t.max():.3f}  n={len(t)}")

    # bag-of-content-embeddings prototype: mean of animal-token embeddings
    def bag(content):
        vecs = []
        for n in dev:
            ids = content[n]
            if not ids:
                vecs.append(torch.zeros(D))
            else:
                vecs.append(text_rows[ids].mean(0))
        return torch.stack(vecs)

    if all(en_content[n] and es_content[n] for n in dev):
        be, bs = bag(en_content), bag(es_content)
        print(f"\nbag-of-animal-token embedding prototype acc ES->EN: {proto_acc(bs, be):.3f}")
        cos, rms_e, rms_s = centered_cos(be, bs)
        print(f"  centered cosine {cos:.3f}  rms es/en {rms_s / max(rms_e, 1e-8):.3f}")
        for k in (1, 2, 4, 8):
            r2, _ = heldout_r2(bs, be, k=k)
            print(f"  held-out R^2 rank-{k}: {r2:.3f}")

    print("\n=== final-layer logit RMS to the english prompt (IMG_START -> first image token) ===")
    W = lm.model.get_output_embeddings().weight[lm.code_start:lm.code_start + lm.codebook].detach().float().cpu()
    # (V, D)
    en = H["en"][-1]
    logits_en = en @ W.T

    def logit_rms(h):
        d = (h @ W.T - logits_en)
        return d.pow(2).mean().sqrt().item()

    def logit_cos(h):
        a = h @ W.T
        a = a - a.mean(-1, keepdim=True)
        b = logits_en - logits_en.mean(-1, keepdim=True)
        return F.cosine_similarity(a, b).mean().item()

    for key in variants:
        print(f"  {key:20} logit_rms {logit_rms(H[key][-1]):8.3f}  centered_logit_cos {logit_cos(H[key][-1]):7.3f}")


if __name__ == "__main__":
    main()
