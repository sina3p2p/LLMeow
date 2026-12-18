"""Few-shot translation of vocabulary tokens, with a cached prompt prefix.

Checks a few probe words against a full forward, then (if --all) scores every
alphabetic token of length >= 4 that is not part of an English training prompt.
"""
import argparse
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

SHOTS = (
    "Spanish: casa. English: house\n"
    "Spanish: agua. English: water\n"
    "Spanish: grande. English: big\n"
    "Spanish: libro. English: book\n"
    "Spanish: día. English: day\n"
    "Spanish: noche. English: night\n"
)
WORD = re.compile(r"^[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+$")
PROBES = ["blanco", "negro", "gris", "elefante", "tigre", "lobo", "gato", "oso",
          "abeja", "cebra", "gorila", "flamenco", "foto", "una", "de", "conejo",
          "zorro", "medusa", "puma", "orca", "castor", "tortuga", "ele", "afr",
          "marino", "africano", "siberiano", "dorado", "rojo", "gigante"]


def bare(piece):
    return piece[1:] if piece.startswith("Ġ") else piece


def content_ids(tok, prompts):
    pre = tok.encode("a photo of a", add_special_tokens=False)
    content = set()
    en = set()
    for p in prompts:
        ids = tok.encode(p, add_special_tokens=False)
        en.update(ids)
        content.update(ids[len(pre):])
    en.update(tok.encode("a photo", add_special_tokens=False))
    return content, en


@torch.no_grad()
def prefill(model, tok, device):
    ids = torch.tensor([tok.encode(SHOTS, add_special_tokens=False)], device=device)
    out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    saved = [(k.detach().clone(), v.detach().clone()) for k, v in zip(past.key_cache, past.value_cache)]
    return saved, past.get_seq_length()


@torch.no_grad()
def suffix_logp(model, tok, saved, seen, words, device):
    suffixes = [tok.encode(f"Spanish: {w}. English:", add_special_tokens=False) for w in words]
    n = len(suffixes)
    width = max(len(s) for s in suffixes)
    cache = DynamicCache()
    for li, (k, v) in enumerate(saved):
        cache.update(k.expand(n, -1, -1, -1).contiguous(),
                     v.expand(n, -1, -1, -1).contiguous(), li)
    cache._seen_tokens = seen
    ids = torch.full((n, width), tok.eos_token_id, dtype=torch.long, device=device)
    attn = torch.zeros(n, seen + width, dtype=torch.long, device=device)
    attn[:, :seen] = 1
    for j, s in enumerate(suffixes):
        ids[j, :len(s)] = torch.tensor(s, device=device)
        attn[j, seen:seen + len(s)] = 1
    logits = model(input_ids=ids, attention_mask=attn, past_key_values=cache,
                   use_cache=False).logits.float()
    out = []
    for j, s in enumerate(suffixes):
        logp = torch.log_softmax(logits[j, len(s) - 1], dim=-1)
        topv, topi = torch.topk(logp, 2)
        out.append((int(topi[0]), int(topi[1]), float(topv[0] - topv[1])))
    del logits
    return out


@torch.no_grad()
def full_forward(model, tok, words, device):
    texts = [SHOTS + f"Spanish: {w}. English:" for w in words]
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
        topv, topi = torch.topk(logp, 1)
        out.append((int(topi[0]), float(topv[0])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    device = "mps"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    content, en = content_ids(tok, cfg["model"]["prompts"])
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa",
        local_files_only=True).to(device).eval()
    saved, seen = prefill(model, tok, device)
    kv = suffix_logp(model, tok, saved, seen, PROBES, device)
    full = full_forward(model, tok, PROBES[:8], device)
    print("probe vs full forward (first 8)", flush=True)
    for w, (i1, i2, margin), (fi, _fv) in zip(PROBES, kv, full):
        a = tok.convert_ids_to_tokens(i1)
        b = tok.convert_ids_to_tokens(i2)
        ok = "MATCH" if i1 == fi else "DIFF"
        flag = "C" if i1 in content else ""
        print(f"  {w:16} {a:16} m {margin:5.2f} {flag:2} 2nd {b:12} {ok}")
    print("--- rest ---")
    for w, (i1, i2, margin) in zip(PROBES[8:], kv[8:]):
        a = tok.convert_ids_to_tokens(i1)
        flag = "C" if i1 in content else ""
        print(f"  {w:16} {a:16} m {margin:5.2f} {flag}")
    if not args.all:
        return
    # full vocabulary
    cands = []
    for piece, i in tok.get_vocab().items():
        b = bare(piece)
        if i in en or len(b) < 4 or not WORD.match(b):
            continue
        cands.append((i, b))
    print(f"candidates {len(cands)}", flush=True)
    hits = []
    bs = args.batch
    for start in range(0, len(cands), bs):
        chunk = cands[start:start + bs]
        preds = suffix_logp(model, tok, saved, seen, [b for _, b in chunk], device)
        for (i, b), (i1, i2, margin) in zip(chunk, preds):
            if i1 in content and margin >= 1.0 and bare(tok.convert_ids_to_tokens(i1)).__len__() >= 3:
                hits.append({"id": i, "src": b, "dst": int(i1),
                             "dst_tok": tok.convert_ids_to_tokens(i1), "margin": round(margin, 3)})
        if start % (bs * 20) == 0:
            print(f"  {start}/{len(cands)} hits {len(hits)}", flush=True)
    json.dump(hits, open("wsp_token_map.json", "w"), ensure_ascii=False, indent=1)
    print(f"wrote {len(hits)} hits", flush=True)


if __name__ == "__main__":
    main()
