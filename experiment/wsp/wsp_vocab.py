"""How do the dev Spanish names break into BPE pieces, and which pieces
are long enough to own an embedding row?

Does not read the hidden test names.
"""
import ast
import json
import re
import unicodedata

from transformers import AutoTokenizer

WORD = re.compile(r"^[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+$")


def load_es():
    tree = ast.parse(open("wsp_eval.py").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("ES not found")


def bare(piece):
    return piece[1:] if piece.startswith("Ġ") else piece


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    en_ids = set()
    for p in cfg["model"]["prompts"]:
        en_ids.update(tok.encode(p, add_special_tokens=False))
    en_ids.update(tok.encode("a photo", add_special_tokens=False))

    es = load_es()
    print(f"dev names {len(es)}")
    long_hits = 0
    for name, phrase in es.items():
        ids = tok.encode(phrase, add_special_tokens=False)
        parts = []
        for i in ids:
            piece = tok.convert_ids_to_tokens(i)
            b = bare(piece)
            flag = ""
            if i in en_ids:
                flag = " EN"
            elif len(b) >= 4:
                flag = " LONG"
                long_hits += 1
            parts.append(f"{b}{flag}")
        print(f"{phrase:28} {parts}")
    print("long non-english pieces", long_hits)

    # how many vocab rows are editable word-like tokens
    n = 0
    n_acc = 0
    examples = []
    vocab = tok.get_vocab()  # token -> id
    for piece, i in vocab.items():
        b = bare(piece)
        if i in en_ids or not WORD.match(b) or len(b) < 4:
            continue
        n += 1
        if any(c in b for c in "áéíóúüñÁÉÍÓÚÜÑ"):
            n_acc += 1
            if len(examples) < 15:
                examples.append(b)
    print(f"editable word tokens len>=4: {n}  accented: {n_acc}")
    print("accented examples", examples)


if __name__ == "__main__":
    main()
