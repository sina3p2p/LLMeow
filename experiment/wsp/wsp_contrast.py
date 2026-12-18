"""Contrastive next-token readout: which Spanish tokens does the base model
associate with each English animal name? Scored on dev classes only.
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
def next_logits(model, tok, prompts, device, batch=8):
    rows = []
    for i in range(0, len(prompts), batch):
        enc = [tok.encode(p, add_special_tokens=False) for p in prompts[i:i + batch]]
        width = max(len(e) for e in enc)
        pad = tok.eos_token_id
        ids = torch.full((len(enc), width), pad, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for j, e in enumerate(enc):
            ids[j, width - len(e):] = torch.tensor(e, device=device)
            mask[j, width - len(e):] = 1
        logits = model(input_ids=ids, attention_mask=mask).logits[:, -1].float().cpu()
        rows.append(logits)
    return torch.cat(rows, 0)


def main():
    cfg = json.load(open(f"{RUN}/run_config.json"))
    es = dev_es(cfg["label_names"])
    dev = list(es)
    device = "mps"
    print("loading base...", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_ID, torch_dtype=torch.float32, attn_implementation="sdpa").to(device).eval()

    formats = {
        "photo": "a photo of a {en}\nuna foto de",
        "photo_sp": "a photo of a {en}\nuna foto de ",
        "says": '"{en}" en español es',
        "called": "a {en} is called a",
    }
    # background prompts with no animal
    bgs = {
        "photo": "a photo of an animal\nuna foto de",
        "photo_sp": "a photo of an animal\nuna foto de ",
        "says": '"animal" en español es',
        "called": "an animal is called a",
    }

    for name, fmt in formats.items():
        print(f"\n======== format {name} ========", flush=True)
        prompts = [fmt.format(en=n) for n in dev]
        logits = next_logits(model, tok, prompts, device)          # (N, V)
        bg = next_logits(model, tok, [bgs[name]], device)[0]
        # also the leave-in mean across classes
        mean = logits.mean(0)
        specs = {
            "raw": logits,
            "minus_bg": logits - bg,
            "minus_mean": logits - mean,
        }
        for spec_name, scores in specs.items():
            hits = {5: 0, 10: 0, 20: 0}
            print(f"\n-- {spec_name} --")
            for i, n in enumerate(dev):
                top = torch.topk(scores[i], 12)
                pieces = [tok.convert_ids_to_tokens(int(j)) for j in top.indices]
                decoded = [tok.decode([int(j)]) for j in top.indices]
                blob = norm_s(" ".join(decoded))
                words = content_words(es[n])
                def rank_hit(k):
                    b = norm_s(" ".join(decoded[:k]))
                    return any(w in b or (len(w) >= 5 and w[:5] in b) for w in words)
                for k in hits:
                    hits[k] += int(rank_hit(k))
                mark = "OK" if rank_hit(12) else "MISS"
                if mark == "OK" or i < 8:
                    print(f"  {n:22} {es[n]!r:24} {mark:4} {decoded[:8]}")
            print(f"  stem hits top5/10/20-ish12: " +
                  " ".join(f"{k}:{hits[k]}/{len(dev)}" for k in hits))


if __name__ == "__main__":
    main()
