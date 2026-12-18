"""Does subtracting the class-name prior separate correct translations from wrong ones?

Dev phrases only. One prior prompt (an ordinary noun, not an animal) and the
same few-shot template as the patch.
"""
import ast
import json
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from wsp_patch import PREFIX, SHOTS

PRIOR_Q = "cosa"  # "thing", not an animal


def dev_pairs():
    tree = ast.parse(open("wsp_eval.py").read())
    es = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ES" for t in node.targets):
            es = ast.literal_eval(node.value)
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    named = [n for n in es if n in cfg["label_names"]]
    rng = random.Random(0)
    rng.shuffle(named)
    dev = sorted(named[:len(named) // 2])
    out = []
    for n in dev:
        rest = es[n]
        for art in ("una ", "un "):
            if rest.startswith(art):
                rest = rest[len(art):]
                break
        out.append((n, rest))
    return out, [p[len("a photo of a "):] for p in cfg["model"]["prompts"]]


@torch.no_grad()
def scores_for(model, tok, phrase, conts, device, batch=8):
    pre = tok.encode(PREFIX.replace("{q}", phrase), add_special_tokens=False)
    eos = tok.eos_token_id
    scores = torch.empty(len(conts))
    for start in range(0, len(conts), batch):
        chunk = conts[start:start + batch]
        width = len(pre) + max(len(c) for c in chunk)
        ids = torch.full((len(chunk), width), eos, dtype=torch.long, device=device)
        for j, c in enumerate(chunk):
            ids[j, :len(pre)] = torch.tensor(pre, device=device)
            ids[j, len(pre):len(pre) + len(c)] = torch.tensor(c, device=device)
        logits = model(input_ids=ids).logits.float()
        base = len(pre) - 1
        for j, c in enumerate(chunk):
            sel = logits[j, base:base + len(c)]
            idx = torch.tensor(c, device=device)
            lp = sel[torch.arange(len(c), device=device), idx] - torch.logsumexp(sel, dim=-1)
            scores[start + j] = lp.mean().cpu()
        del logits
    return scores


def report(tag, scores, names, correct):
    topv, topi = torch.topk(scores, 2)
    best = names[int(topi[0])]
    margin = float(topv[0] - topv[1])
    flag = "OK" if best == correct else "WRONG"
    return best, margin, flag


def main():
    pairs, names = dev_pairs()
    device = "mps"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa",
        local_files_only=True).to(device).eval()
    model.config.use_cache = False
    conts = [tok.encode(" " + n, add_special_tokens=False) for n in names]
    name_index = {n: i for i, n in enumerate(names)}
    print("prior", flush=True)
    prior = scores_for(model, tok, PRIOR_Q, conts, device)
    raw_ok = pmi_ok = 0
    print(f"{'phrase':22} {'raw':22} {'m':6} {'pmi':22} {'m':6}", flush=True)
    for correct, phrase in pairs:
        cond = scores_for(model, tok, phrase, conts, device)
        pmi = cond - prior
        b1, m1, f1 = report("raw", cond, names, correct)
        b2, m2, f2 = report("pmi", pmi, names, correct)
        raw_ok += f1 == "OK"
        pmi_ok += f2 == "OK"
        # margin of the CORRECT name over the best other, so a miss still shows how close
        ci = name_index[correct]
        raw_gap = float(cond[ci] - torch.cat([cond[:ci], cond[ci + 1:]]).max())
        pmi_gap = float(pmi[ci] - torch.cat([pmi[:ci], pmi[ci + 1:]]).max())
        print(f"{phrase:22} {b1:22} {m1:6.3f} {f1:5} {b2:22} {m2:6.3f} {f2:5} "
              f"correct-gap raw {raw_gap:+.3f} pmi {pmi_gap:+.3f}", flush=True)
    print(f"raw top1 {raw_ok}/24  pmi top1 {pmi_ok}/24", flush=True)
    print("shots", SHOTS.splitlines()[0], flush=True)


if __name__ == "__main__":
    main()
