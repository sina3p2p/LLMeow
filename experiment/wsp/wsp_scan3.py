"""Translate alphabetic tokens whose surface form has length 3."""
import json
import re

from transformers import AutoModelForCausalLM, AutoTokenizer

from wsp_scan import bare, content_ids, prefill, suffix_logp

WORD = re.compile(r"^[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+$")


def main():
    import torch
    device = "mps"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    content, en = content_ids(tok, cfg["model"]["prompts"])
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa",
        local_files_only=True).to(device).eval()
    saved, seen = prefill(model, tok, device)
    cands = [(i, bare(piece)) for piece, i in tok.get_vocab().items()
             if i not in en and len(bare(piece)) == 3 and WORD.match(bare(piece))]
    print(f"candidates {len(cands)}", flush=True)
    hits = []
    bs = 24
    for start in range(0, len(cands), bs):
        chunk = cands[start:start + bs]
        preds = suffix_logp(model, tok, saved, seen, [b for _, b in chunk], device)
        for (i, b), (i1, _i2, margin) in zip(chunk, preds):
            dst = tok.convert_ids_to_tokens(i1)
            if i1 in content and margin >= 1.0 and len(bare(dst)) >= 3:
                hits.append({"id": i, "src": b, "dst": int(i1), "dst_tok": dst,
                             "margin": round(margin, 3)})
        if start % (bs * 40) == 0:
            print(f"  {start}/{len(cands)} hits {len(hits)}", flush=True)
    json.dump(hits, open("wsp_token_map3.json", "w"), ensure_ascii=False, indent=1)
    print(f"wrote {len(hits)}", flush=True)


if __name__ == "__main__":
    main()
