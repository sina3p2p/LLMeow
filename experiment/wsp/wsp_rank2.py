"""Few-shot, non-animal prompts: can the base model rank the English class?

Shots are ordinary Spanish words, never animal names. Queries are dev only.
"""
import ast
import json
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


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


def animal(phrase):
    for art in ("una ", "un "):
        if phrase.startswith(art):
            return phrase[len(art):]
    return phrase


@torch.no_grad()
def rank(model, tok, prefix, names, device, batch=16):
    pre = tok.encode(prefix, add_special_tokens=False)
    conts = [tok.encode(" " + n, add_special_tokens=False) for n in names]
    scores = torch.empty(len(names))
    for start in range(0, len(names), batch):
        chunk = conts[start:start + batch]
        width = len(pre) + max(len(c) for c in chunk)
        ids = torch.full((len(chunk), width), tok.eos_token_id, dtype=torch.long, device=device)
        attn = torch.zeros_like(ids)
        for j, c in enumerate(chunk):
            seq = pre + c
            ids[j, :len(seq)] = torch.tensor(seq, device=device)
            attn[j, :len(seq)] = 1
        logits = model(input_ids=ids, attention_mask=attn).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        for j, c in enumerate(chunk):
            base = len(pre)
            idx = torch.tensor(c, device=device)
            pos = torch.arange(base - 1, base - 1 + len(c), device=device)
            scores[start + j] = logp[j, pos, idx].mean()
    return scores.cpu()


def main():
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    names = cfg["label_names"]
    es = load_es()
    dev = dev_names(names, es)
    device = "mps"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa").to(device).eval()

    shots = (
        "Spanish: blanco. English: white\n"
        "Spanish: casa. English: house\n"
        "Spanish: agua. English: water\n"
        "Spanish: grande. English: big\n"
        "Spanish: rojo. English: red\n"
        "Spanish: libro. English: book\n"
    )
    templates = [
        shots + "Spanish: {q}. English:",
        shots + "Spanish: un {q}. English: a",
        "Spanish: {q}. English:",
    ]
    for tmpl in templates:
        hit1 = hit5 = 0
        margins_ok, margins_bad = [], []
        print(f"\n== template {len(tmpl)} chars ==", flush=True)
        for n in dev:
            q = animal(es[n])
            scores = rank(model, tok, tmpl.format(q=q), names, device)
            topv, topi = scores.topk(5)
            best = names[topi[0]]
            ok = best == n
            hit1 += ok
            hit5 += n in {names[i] for i in topi.tolist()}
            margin = float(topv[0] - topv[1])
            (margins_ok if ok else margins_bad).append(margin)
            print(f"  {q:22} -> {best:28} margin {margin:.3f} {'OK' if ok else ''}", flush=True)
        print(f"top1 {hit1}/{len(dev)}  top5 {hit5}/{len(dev)}", flush=True)
        if margins_ok:
            print(f"  margin when correct  mean {sum(margins_ok)/len(margins_ok):.3f}  min {min(margins_ok):.3f}")
        if margins_bad:
            print(f"  margin when wrong    mean {sum(margins_bad)/len(margins_bad):.3f}  max {max(margins_bad):.3f}")


if __name__ == "__main__":
    main()
