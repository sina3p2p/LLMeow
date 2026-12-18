"""Short translation prompts on the dev pieces, plus a random sample of long tokens.

Used to pick a margin that copies real translations and skips fragments.
"""
import ast
import json
import random
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WORD = re.compile(r"^[A-Za-z]+$")
PROMPTS = {
    "en": "Spanish: {w}. English:",
    "means": "The Spanish word {w} means",
}


def load_es():
    tree = ast.parse(open("wsp_eval.py").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("ES not found")


def bare(piece):
    return piece[1:] if piece.startswith("Ġ") else piece


@torch.no_grad()
def first_token(model, tok, texts, device):
    enc = [tok.encode(t, add_special_tokens=False) for t in texts]
    width = max(len(e) for e in enc)
    ids = torch.full((len(enc), width), tok.eos_token_id, dtype=torch.long, device=device)
    attn = torch.zeros_like(ids)
    for j, e in enumerate(enc):
        ids[j, :len(e)] = torch.tensor(e, device=device)
        attn[j, :len(e)] = 1
    logits = model(input_ids=ids, attention_mask=attn).logits.float()
    out = []
    for j, e in enumerate(enc):
        logp = torch.log_softmax(logits[j, len(e) - 1], dim=-1)
        topv, topi = torch.topk(logp, 2)
        out.append((int(topi[0]), int(topi[1]), float(topv[0] - topv[1]), float(topv[0].exp())))
    del logits
    return out


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    pre = tok.encode("a photo of a", add_special_tokens=False)
    content = set()
    en_ids = set()
    for p in cfg["model"]["prompts"]:
        ids = tok.encode(p, add_special_tokens=False)
        en_ids.update(ids)
        content.update(ids[len(pre):])
    es = load_es()
    pieces = []
    seen = set()
    for phrase in es.values():
        for i in tok.encode(phrase, add_special_tokens=False):
            b = bare(tok.convert_ids_to_tokens(i))
            if len(b) >= 3 and b not in seen and WORD.match(b):
                seen.add(b)
                pieces.append(b)
    rng = random.Random(0)
    pool = []
    for piece, i in tok.get_vocab().items():
        b = bare(piece)
        if i in en_ids or len(b) < 5 or not WORD.match(b):
            continue
        pool.append(b)
    print(f"len>=5 ascii tokens outside English prompts: {len(pool)}", flush=True)
    sample = rng.sample(pool, 80)
    device = "mps"
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa",
        local_files_only=True).to(device).eval()

    def run(label, words, template):
        print(f"\n== {label} n={len(words)} ==", flush=True)
        hit = 0
        shown = 0
        for start in range(0, len(words), 16):
            chunk = words[start:start + 16]
            texts = [template.format(w=w) for w in chunk]
            preds = first_token(model, tok, texts, device)
            for w, (i1, i2, margin, prob) in zip(chunk, preds):
                if i1 not in content or margin < 1.0:
                    continue
                hit += 1
                if shown < 40:
                    a = tok.convert_ids_to_tokens(i1)
                    b = tok.convert_ids_to_tokens(i2)
                    print(f"  {w:18} -> {a:16} m {margin:5.2f} p {prob:5.3f}  2nd {b}")
                    shown += 1
        print(f"content & margin>=1: {hit}/{len(words)}")

    run("pieces / Spanish-English", pieces, PROMPTS["en"])
    run("pieces / means", pieces, PROMPTS["means"])
    run("sample / Spanish-English", sample, PROMPTS["en"])


if __name__ == "__main__":
    main()
