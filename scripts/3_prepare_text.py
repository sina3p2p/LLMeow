"""
Plain text for "replay" during training, so the model keeps the languages it already
knows while it learns images. Built once, kept on the Volume.

Source: Wikipedia in several languages (streamed, only the first articles of each dump).
Tokenized with the model's tokenizer into fixed chunks of TEXT_LEN tokens.

    modal run --detach modal_run.py --script 3_prepare_text.py
    # other languages / sizes:
    modal run --detach modal_run.py --script 3_prepare_text.py --env "TEXT_LANGS=en,fr,de FORCE=1"

Output: <WORKSPACE>/datasets/text_replay.pt = {"langs": {lang: (N, L) int32}, "len": L, ...}
The last 128 chunks of each language are held out by train.py for perplexity checks.
"""

import os

import torch
from transformers import AutoTokenizer

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

from llmeow.config import WORKSPACE, env

LLM_ID = env("LLM_ID", "Qwen/Qwen2.5-0.5B")
OUT = env("TEXT_PATH", f"{WORKSPACE}/datasets/text_replay.pt")
L = env("TEXT_LEN", 256)
# Languages Qwen2.5 handles well (Wikipedia codes); English gets the largest share
LANGS = env("TEXT_LANGS", "en,zh,es,fr,de,pt,it,ru,ja,ko,ar,fa,tr,vi").split(",")
EN_TOKENS = env("EN_TOKENS", 20_000_000)
OTHER_TOKENS = env("OTHER_TOKENS", 2_000_000)      # per other language

if os.path.exists(OUT) and os.environ.get("FORCE") != "1":
    print(f"{OUT} already exists (FORCE=1 to rebuild)")
    raise SystemExit(0)

from datasets import load_dataset  # noqa: E402

tok = AutoTokenizer.from_pretrained(LLM_ID)
EOS = tok.eos_token_id


def chunks(texts, budget, name):
    buf, out = [], []
    batch = []
    for t in texts:
        if t and t.strip():
            batch.append(t[:20000])                   # very long articles: the start is enough
        if len(batch) == 128:
            for ids in tok(batch, add_special_tokens=False)["input_ids"]:
                buf.extend(ids + [EOS])
            batch = []
            while len(buf) >= L:
                out.append(buf[:L])
                del buf[:L]
            if len(out) * L >= budget:
                break
    print(f"{name}: {len(out)} chunks ({len(out) * L / 1e6:.1f}M tokens)", flush=True)
    return torch.tensor(out, dtype=torch.int32)


def wikipedia(lang):
    for row in load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True):
        yield row["text"]


os.makedirs(os.path.dirname(OUT), exist_ok=True)
data = {}
for lang in LANGS:
    lang = lang.strip()
    try:
        data[lang] = chunks(wikipedia(lang), EN_TOKENS if lang == "en" else OTHER_TOKENS, lang)
    except Exception as e:
        print(f"{lang}: skipped ({type(e).__name__}: {e})", flush=True)
assert "en" in data, "English text is required"

torch.save({"langs": data, "len": L, "llm_id": LLM_ID}, OUT + ".tmp")
os.replace(OUT + ".tmp", OUT)
print(f"Saved {OUT}: {', '.join(data)}")
