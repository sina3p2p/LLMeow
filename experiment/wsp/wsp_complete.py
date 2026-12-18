"""Can the base model finish a BPE stem into a word, and is that word translatable?

Stems are taken from dev names only as probes.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from wsp_scan import SHOTS, prefill, suffix_logp, content_ids, bare

STEMS = ["ele", "ibur", "flam", "cone", "tort", "cast", "orro", "ato", "obo", "cam",
         "esc", "med", "mari", "coc", "ard", "blan", "negr", "gris", "roj", "dor",
         "gig", "ant", "afric", "ping", "guac", "leop", "guep", "chimp", "escorp",
         "tarant", "pelic", "aguil", "cebr", "tig", "gat", "lob", "os", "abej",
         "pum", "orc", "zorr", "medus", "carner", "conej", "flamenc", "blanc",
         "negr", "siber", "elef", "elefan"]


@torch.no_grad()
def complete(model, tok, words, device):
    """Greedy completion of 'Spanish: STEM' until a space-prefixed token."""
    prefixes = [f"Spanish: {w}" for w in words]
    enc = [tok.encode(p, add_special_tokens=False) for p in prefixes]
    width = max(len(e) for e in enc)
    ids = torch.full((len(enc), width), tok.eos_token_id, dtype=torch.long, device=device)
    attn = torch.zeros_like(ids)
    for j, e in enumerate(enc):
        ids[j, :len(e)] = torch.tensor(e, device=device)
        attn[j, :len(e)] = 1
    out = model(input_ids=ids, attention_mask=attn, use_cache=True)
    past = out.past_key_values
    nxt = out.logits[:, -1].argmax(-1)
    done = [""] * len(words)
    alive = [True] * len(words)
    for _ in range(3):
        step_ids = []
        for j, tid in enumerate(nxt.tolist()):
            if not alive[j]:
                step_ids.append(tok.eos_token_id)
                continue
            piece = tok.convert_ids_to_tokens(tid)
            if piece.startswith("Ġ") or not piece.isalpha():
                alive[j] = False
                step_ids.append(tok.eos_token_id)
                continue
            done[j] += piece
            step_ids.append(tid)
        if not any(alive):
            break
        step = torch.tensor(step_ids, device=device).unsqueeze(1)
        attn = torch.cat([attn, torch.ones(len(words), 1, dtype=torch.long, device=device)], 1)
        out = model(input_ids=step, attention_mask=attn, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1)
    return [w + extra for w, extra in zip(words, done)]


def main():
    device = "mps"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    import json
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    content, _en = content_ids(tok, cfg["model"]["prompts"])
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa",
        local_files_only=True).to(device).eval()
    words = complete(model, tok, STEMS, device)
    saved, seen = prefill(model, tok, device)
    preds = suffix_logp(model, tok, saved, seen, words, device)
    for stem, word, (i1, i2, margin) in zip(STEMS, words, preds):
        a = tok.convert_ids_to_tokens(i1)
        flag = "C" if i1 in content else ""
        extra = word[len(stem):]
        print(f"{stem:10} +{extra:12} -> {a:16} m {margin:5.2f} {flag}")


if __name__ == "__main__":
    main()
