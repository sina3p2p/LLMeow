"""Ask the base model what each dev-name piece means.

Pieces only (from the visible ES dict). Prints the top predicted token and
whether it is one of the English class-name tokens.
"""
import ast
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SHOTS = (
    "Spanish: blanco. English: white\n"
    "Spanish: casa. English: house\n"
    "Spanish: agua. English: water\n"
    "Spanish: grande. English: big\n"
    "Spanish: rojo. English: red\n"
    "Spanish: libro. English: book\n"
)


def load_es():
    tree = ast.parse(open("wsp_eval.py").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("ES not found")


def bare(piece):
    return piece[1:] if piece.startswith("Ġ") else piece


@torch.no_grad()
def rank_words(model, tok, words, device):
    """Top-1 next token and its margin over the runner-up, for each word."""
    prefixes = [SHOTS + f"Spanish: {w}. English:" for w in words]
    enc = [tok.encode(p, add_special_tokens=False) for p in prefixes]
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
        topv, topi = torch.topk(logp, 5)
        out.append((topi.tolist(), topv.tolist()))
    return out


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    pre = tok.encode("a photo of a", add_special_tokens=False)
    content = set()
    for p in cfg["model"]["prompts"]:
        ids = tok.encode(p, add_special_tokens=False)
        content.update(ids[len(pre):])
    es = load_es()
    words = []
    seen = set()
    for phrase in es.values():
        for i in tok.encode(phrase, add_special_tokens=False):
            piece = tok.convert_ids_to_tokens(i)
            b = bare(piece)
            if len(b) < 3 or b in seen:
                continue
            if b in {"una", "un"}:
                continue
            seen.add(b)
            words.append(b)
    for w in ("foto", "una", "de"):
        words.append(w)
    print(f"pieces {len(words)}", flush=True)
    device = "mps"
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa",
        local_files_only=True).to(device).eval()
    # batch to keep memory down
    preds = []
    for start in range(0, len(words), 8):
        preds.extend(rank_words(model, tok, words[start:start + 8], device))
        print(f"  {start + len(preds)}", flush=True) if False else None
    n_content = 0
    for w, (ids, lps) in zip(words, preds):
        top = tok.convert_ids_to_tokens(ids[0])
        second = tok.convert_ids_to_tokens(ids[1])
        margin = lps[0] - lps[1]
        flag = "CONTENT" if ids[0] in content else ""
        if ids[0] in content:
            n_content += 1
        tops = " ".join(tok.convert_ids_to_tokens(i) for i in ids)
        print(f"{w:16} {top:16} m {margin:5.2f} {flag:8} {tops}")
    print(f"top1 is a class-name token: {n_content}/{len(words)}")


if __name__ == "__main__":
    main()
