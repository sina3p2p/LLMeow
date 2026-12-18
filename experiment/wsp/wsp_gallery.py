"""Spanish dev prompts vs all English class states in the base model.

Reports top-1 / top-5 and the cosine margin of the correct class, so we can
see whether a nearest-neighbor rewrite would help or poison.
"""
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


def dev_names(label_names, es):
    named = [n for n in es if n in label_names]
    rng = random.Random(0)
    rng.shuffle(named)
    return sorted(named[:len(named) // 2])


@torch.no_grad()
def last_h(model, tok, texts, device, layer, batch=64):
    enc = [tok.encode(t, add_special_tokens=False) for t in texts]
    width = max(len(e) for e in enc)
    pad = tok.eos_token_id
    out = []
    for start in range(0, len(enc), batch):
        chunk = enc[start:start + batch]
        ids = torch.full((len(chunk), width), pad, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for j, e in enumerate(chunk):
            ids[j, width - len(e):] = torch.tensor(e, device=device)
            mask[j, width - len(e):] = 1
        hs = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        out.append(hs[layer][:, -1, :].float().cpu())
    return torch.cat(out, 0)


def report(tag, query, gallery):
    q = query / query.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    g = gallery / gallery.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    sim = q @ g.T
    top = sim.topk(5, dim=-1)
    n = query.shape[0]
    # gallery is ordered as all classes, then we only query a subset whose
    # correct column is `correct` passed separately. Here query rows align
    # with an index list stored on the tensor.
    correct = query.correct
    hit1 = (top.indices[:, 0] == correct).float().mean()
    hit5 = (top.indices == correct.unsqueeze(1)).any(-1).float().mean()
    # margin: correct cosine minus best other
    rows = torch.arange(n)
    good = sim[rows, correct]
    sim2 = sim.clone()
    sim2[rows, correct] = -2
    margin = good - sim2.max(-1).values
    print(f"{tag}: top1 {float(hit1):.2f}  top5 {float(hit5):.2f}  "
          f"margin mean {float(margin.mean()):+.3f}  "
          f"frac margin>0.02 {float((margin > 0.02).float().mean()):.2f}  "
          f"frac margin>0.05 {float((margin > 0.05).float().mean()):.2f}")
    # among positive-margin queries, precision
    for thr in (0.0, 0.02, 0.05):
        keep = margin > thr
        if keep.sum() == 0:
            continue
        prec = (top.indices[keep, 0] == correct[keep]).float().mean()
        print(f"    thr {thr:.2f}: keep {int(keep.sum())}/{n}  precision {float(prec):.2f}")


def main():
    cfg = json.load(open(f"{RUN}/run_config.json"))
    names = cfg["label_names"]
    es = load_es()
    dev = dev_names(names, es)
    dev_idx = torch.tensor([names.index(n) for n in dev])
    device = "mps"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa").to(device).eval()

    en_name = names  # all 398, English only
    en_full = [f"a photo of a {n}" for n in names]
    es_name = []
    es_full = []
    for n in dev:
        phrase = es[n]
        for art in ("una ", "un "):
            if phrase.startswith(art):
                es_name.append(phrase[len(art):])
                break
        else:
            es_name.append(phrase)
        es_full.append(f"una foto de {es[n]}")

    for layer in (8, 12):
        print(f"\nlayer {layer}")
        G_name = last_h(model, tok, en_name, device, layer)
        G_full = last_h(model, tok, en_full, device, layer)
        Q_name = last_h(model, tok, es_name, device, layer)
        Q_full = last_h(model, tok, es_full, device, layer)
        Q_name.correct = dev_idx
        Q_full.correct = dev_idx
        report("  es name vs en name", Q_name, G_name)
        report("  es full vs en full", Q_full, G_full)
        report("  es full vs en name", Q_full, G_name)


if __name__ == "__main__":
    main()
