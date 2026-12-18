"""Loss of general embedding edits (no test-split Spanish names).

Template words and other non-animal Spanish vocabulary are copied onto the
matching English token. A prefix/cognate rule copies a class token only when
base-model geometry agrees. An oracle that uses dev names is reported as a
ceiling and is not a candidate patch.
"""
import ast
import json
import random

import torch
import torch.nn.functional as F
from safetensors import safe_open

from image_lm import ImageLM
from wsp_probe import mean_loss, val_index

RUN = "runs/imnet_animals_2d"
BASE = ("/Users/sina/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/"
        "060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors")

# General Spanish vocabulary, not animal names. Values are English words whose
# embedding we copy. Multi-token sources get the English vector on each piece.
GENERAL = {
    "blanco": "white", "negro": "black", "rojo": "red", "gris": "grey",
    "dorado": "gold", "verde": "green", "azul": "blue", "amarillo": "yellow",
    "africano": "African", "africana": "African", "siberiano": "Siberian",
    "europeo": "European", "gigante": "giant", "enano": "dwarf",
    "marino": "sea", "rey": "king", "real": "king",
}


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


def main():
    cfg = json.load(open(f"{RUN}/run_config.json"))
    label_names = cfg["label_names"]
    es = dev_es(label_names)
    dev = list(es)
    print("loading...", flush=True)
    lm = ImageLM.load(RUN)
    lm.model.eval()
    tok = lm.tokenizer
    E = lm.model.get_input_embeddings().weight
    saved = E.detach().clone()
    with safe_open(BASE, framework="pt") as f:
        Eb = f.get_tensor("model.embed_tokens.weight").float()

    en_ids = set()
    for p in lm.prompts:
        en_ids.update(tok.encode(p, add_special_tokens=False))
    template_ids = set(tok.encode("a photo of a", add_special_tokens=False))

    def usable(i):
        return i is not None and i not in en_ids and i < lm.code_start

    # template pairs: spanish token -> english token id
    tmpl_pairs = (("una", "a"), ("Ġuna", "Ġa"), ("Ġun", "Ġa"), ("un", "a"),
                  ("Ġfoto", "Ġphoto"), ("foto", "photo"), ("Ġde", "Ġof"), ("de", "of"))
    tmpl = []
    for a, b in tmpl_pairs:
        ia, ib = tok.convert_tokens_to_ids(a), tok.convert_tokens_to_ids(b)
        if usable(ia) and ib is not None and ib < lm.code_start:
            tmpl.append((ia, ib))
    print("template", [(tok.convert_ids_to_tokens(a), tok.convert_ids_to_tokens(b)) for a, b in tmpl])

    # general vocab: each source token gets the mean of the English word's tokens
    general_rows = {}  # id -> vector on CPU
    for src, dst in GENERAL.items():
        # Only the mid-sentence (leading-space) tokenization, and only pieces
        # whose surface form is at least 4 characters. That keeps "blanco" and
        # "africano"'s longer pieces, and drops fragments like "d" or "ro".
        s_ids = [i for i in tok.encode(" " + src, add_special_tokens=False) if usable(i)]
        d_ids = tok.encode(" " + dst, add_special_tokens=False)
        if not d_ids:
            d_ids = tok.encode(dst, add_special_tokens=False)
        d_ids = [i for i in d_ids if i < lm.code_start]
        if not s_ids or not d_ids:
            print(f"  skip general {src!r}->{dst!r} src {s_ids} dst {d_ids}")
            continue
        target = saved[d_ids].float().mean(0).cpu()
        for i in s_ids:
            piece = tok.convert_ids_to_tokens(i)
            bare = piece[1:] if piece.startswith("Ġ") else piece
            if len(bare) < 4:
                print(f"  drop short {piece!r} from {src!r}")
                continue
            general_rows[i] = target
            print(f"  general {piece!r:15} <- {dst!r}")

    # prefix cognates among class-specific tokens
    owners = {}
    for ci, name in enumerate(label_names):
        ids = [i for i in tok.encode(lm.prompts[ci], add_special_tokens=False) if i not in template_ids]
        for i in ids:
            owners.setdefault(i, []).append(ci)
    keys = []
    for i, cs in owners.items():
        if len(cs) != 1 or i >= Eb.shape[0]:
            continue
        s = tok.convert_ids_to_tokens(i).replace("Ġ", "").lower()
        if len(s) >= 5:
            keys.append((i, s, cs[0]))
    print(f"prefix keys: {len(keys)}")

    def normed(x):
        return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    Eb_k = normed(Eb[[k[0] for k in keys]])

    cognate = {}  # id -> class index
    # scan tokens that are not english prompt tokens, length>=3
    # only record ones that are a prefix (or the key is a prefix of the token)
    # This loop over the whole vocab is fine.
    En = normed(Eb[:lm.code_start])
    # For speed, only test tokens that appear in dev spanish prompts PLUS a
    # general rule evaluated later inside apply() for the loss. For the loss
    # we need the rule on all tokens that might appear. Dev prompts are enough
    # to measure dev loss. For a fair rule we apply it to every token.
    # Vectorized: for each key, find tokens whose string... strings aren't vectorized.
    # Apply only to tokens with cosine>0.35 to some key, then check prefix. 
    print("cognate scan...", flush=True)
    step = 8192
    hits = []
    for s0 in range(0, lm.code_start, step):
        sl = slice(s0, s0 + step)
        sims = Eb_k @ En[sl].T  # (K, step)
        val, idx = sims.max(0)
        for row, (v, j) in enumerate(zip(val.tolist(), idx.tolist())):
            if v < 0.28:
                continue
            tid = s0 + row
            if tid in en_ids:
                continue
            piece = tok.convert_ids_to_tokens(tid).replace("Ġ", "").lower()
            if len(piece) < 3:
                continue
            key_s = keys[j][1]
            if piece.startswith(key_s[:4]) or key_s.startswith(piece) and len(piece) >= 4:
                # margin vs other classes
                win = keys[j][2]
                same = sims[:, row].clone()
                for t, (_, _, c) in enumerate(keys):
                    if c == win:
                        same[t] = -1
                second = float(same.max())
                if v - second >= 0.05:
                    hits.append((tid, win, v, piece, key_s))
    print(f"cognate hits: {len(hits)}")
    # show the ones that appear in dev prompts
    dev_toks = set()
    for n in dev:
        dev_toks.update(tok.encode(f"una foto de {es[n]}", add_special_tokens=False))
    for tid, win, v, piece, key_s in hits:
        if tid in dev_toks:
            print(f"  dev token {piece!r:12} -> {label_names[win]:20} via {key_s!r:12} cos {v:.3f}")

    cognate_rows = {}
    class_vec = {}
    for ci in range(len(label_names)):
        ids = [i for i in tok.encode(lm.prompts[ci], add_special_tokens=False) if i not in template_ids]
        class_vec[ci] = saved[ids].float().mean(0).cpu() if ids else saved[0].float().cpu()
    for tid, win, *_ in hits:
        cognate_rows[tid] = class_vec[win]

    # ---- losses ----
    seed = cfg["config"].get("SEED", 0)
    val_images = cfg["config"].get("VAL_IMAGES", 2000)
    by_class, codes = val_index(label_names)
    items = []
    for n in dev:
        for gi in by_class.get(label_names.index(n), [])[:2]:
            items.append((n, gi))
    gis = [gi for _, gi in items]
    texts = {
        "en": [lm.prompts[label_names.index(n)] for n, _ in items],
        "es": [f"una foto de {es[n]}" for n, _ in items],
        "un": ["a photo"] * len(items),
    }

    def apply_rows(rows, also_tmpl=True):
        with torch.no_grad():
            E.copy_(saved)
            if also_tmpl:
                for ia, ib in tmpl:
                    E[ia].copy_(saved[ib])
            for i, vec in rows.items():
                if i in {ia for ia, _ in tmpl}:
                    continue
                E[i].copy_(vec.to(E.device))

    def report(tag, rows, also_tmpl=True):
        apply_rows(rows, also_tmpl=also_tmpl)
        en = mean_loss(lm, texts["en"], gis, codes)
        esl = mean_loss(lm, texts["es"], gis, codes)
        un = mean_loss(lm, texts["un"], gis, codes)
        steer = 100 * (un - esl) / max(un - en, 1e-9)
        print(f"{tag:24} en {en:.4f} es {esl:.4f} un {un:.4f} steer {steer:7.1f}%", flush=True)
        with torch.no_grad():
            E.copy_(saved)

    # oracle ceiling, dev names, sum-matched
    oracle = {}
    for n in dev:
        ci = label_names.index(n)
        en_ids_c = [i for i in tok.encode(lm.prompts[ci], add_special_tokens=False) if i not in template_ids]
        sp = [i for i in tok.encode(f"una foto de {es[n]}", add_special_tokens=False)
              if i not in en_ids and i < lm.code_start and i not in {a for a, _ in tmpl}]
        if not en_ids_c or not sp:
            continue
        total = saved[en_ids_c].float().sum(0)
        each = (total / len(sp)).cpu()
        for i in sp:
            oracle[i] = each

    print("\n=== losses ===", flush=True)
    report("template", {})
    report("template+general", general_rows)
    report("template+cognate", cognate_rows)
    report("template+gen+cog", {**general_rows, **cognate_rows})
    report("oracle-sum", oracle)


if __name__ == "__main__":
    main()
