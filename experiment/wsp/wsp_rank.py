"""Does the base model rank the right English class given a dev Spanish name?

Teacher-forced logprob of each English class name, restricted to the 398 names.
Only dev Spanish strings are used as queries.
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
def rank(model, tok, prefix, names, device, batch=32):
    """Logprob of each name given an identical prefix. Returns (n_names,) tensor."""
    pre = tok.encode(prefix, add_special_tokens=False)
    conts = [tok.encode(" " + n, add_special_tokens=False) for n in names]
    # score token by token via a packed forward of prefix+cont
    scores = torch.empty(len(names))
    for start in range(0, len(names), batch):
        chunk = conts[start:start + batch]
        width = len(pre) + max(len(c) for c in chunk)
        ids = torch.full((len(chunk), width), tok.eos_token_id, dtype=torch.long, device=device)
        for j, c in enumerate(chunk):
            seq = pre + c
            ids[j, :len(seq)] = torch.tensor(seq, device=device)
        logits = model(input_ids=ids).logits.float()
        for j, c in enumerate(chunk):
            # positions of continuation tokens: they are predicted from the previous position
            lp = 0.0
            base = len(pre)
            for t, tid in enumerate(c):
                lp += torch.log_softmax(logits[j, base + t - 1], dim=-1)[tid]
            scores[start + j] = lp / len(c)
    return scores


def main():
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    names = cfg["label_names"]
    es = load_es()
    dev = dev_names(names, es)
    device = "mps"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa").to(device).eval()

    templates = [
        "{q} in English is",
        "Spanish: {q}. English:",
        "The Spanish word '{q}' means",
        "{q} =",
    ]
    idx = {n: i for i, n in enumerate(names)}
    for tmpl in templates:
        hit1 = hit5 = 0
        print(f"\n== {tmpl} ==")
        for n in dev:
            q = animal(es[n])
            scores = rank(model, tok, tmpl.format(q=q), names, device)
            top = scores.topk(5).indices.tolist()
            ok = names[top[0]] == n
            hit1 += ok
            hit5 += n in {names[i] for i in top}
            mark = "OK" if ok else ""
            print(f"  {q:22} -> {names[top[0]]:22} {mark}")
        print(f"top1 {hit1}/{len(dev)}  top5 {hit5}/{len(dev)}")


if __name__ == "__main__":
    main()
