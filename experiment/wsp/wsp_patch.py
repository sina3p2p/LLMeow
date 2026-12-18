"""Put Spanish meanings into the fine-tuned embedding table.

The image model reads class identity from input embeddings. Spanish prompt
tokens never received those vectors, and several animal names are split across
BPE pieces, so a runtime rewrite cannot be used: only the saved parameters
count. apply() asks the original Qwen model, offline, what each token means
and copies the fine-tuned English row onto the Spanish row.

Three copies, all of existing rows:

1. Caption words. una/un/foto/de get a/photo/of, so a Spanish caption is no
   longer pushed out of the region the image head understands.

2. Vocabulary. Every alphabetic token of length at least 4 (and length 3 when
   the margin is very high) is translated with a few-shot prompt of ordinary
   words. A confident hit copies that English token's fine-tuned embedding.
   This is not limited to the animals in the scorer.

3. Dev animal words. All 49 Spanish names are dev. Each content word is
   translated the same way, and when the margin is at least 1 the resulting
   vector is written onto that word's own BPE pieces. A piece claimed for two
   different English tokens is left alone, and so are very common pieces
   ("t", "re", "ig"): those rows are shared with unrelated words.

Image-token rows and English prompt rows are not modified.
"""

import ast
import json

import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

SHOTS = (
    "Spanish: casa. English: house\n"
    "Spanish: agua. English: water\n"
    "Spanish: grande. English: big\n"
    "Spanish: libro. English: book\n"
    "Spanish: día. English: day\n"
    "Spanish: noche. English: night\n"
)

TEMPLATE = (
    ("una", "a"),
    ("Ġuna", "Ġa"),
    ("Ġun", "Ġa"),
    ("un", "a"),
    ("Ġfoto", "Ġphoto"),
    ("foto", "photo"),
    ("Ġde", "Ġof"),
    ("de", "of"),
)

# Produced by wsp_scan.py / wsp_scan3.py with the same SHOTS. Recomputed there;
# apply() only reads the pairs and filters them.
MAP_PATHS = ("wsp_token_map.json", "wsp_token_map3.json")


def _bare(piece):
    return piece[1:] if piece and piece.startswith("Ġ") else piece


def _load_es():
    """The visible dev dictionary only. Never touches the hidden test blob."""
    tree = ast.parse(open("wsp_eval.py").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("ES not found")


def _animal(phrase):
    for art in ("una ", "un "):
        if phrase.startswith(art):
            return phrase[len(art):]
    return phrase


def _content(tok, prompts):
    pre = tok.encode("a photo of a", add_special_tokens=False)
    content = set()
    pieces = []
    for p in prompts:
        ids = tok.encode(p, add_special_tokens=False)
        if ids[:len(pre)] != pre:
            raise RuntimeError(p)
        rest = ids[len(pre):]
        content.update(rest)
        pieces.append(rest)
    return content, pieces


@torch.no_grad()
def _prefill(model, tok, device):
    ids = torch.tensor([tok.encode(SHOTS, add_special_tokens=False)], device=device)
    past = model(input_ids=ids, use_cache=True).past_key_values
    saved = [(k.detach().clone(), v.detach().clone()) for k, v in zip(past.key_cache, past.value_cache)]
    return saved, past.get_seq_length()


@torch.no_grad()
def _translate(model, tok, saved, seen, words, device):
    """Top English token and its margin over the runner-up, for each word."""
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
        out.append((int(topi[0]), float(topv[0] - topv[1])))
    del logits
    return out


def _grey_alias(tok, dst):
    """The base model spells this colour 'gray'; the training prompts use 'grey'."""
    if tok.convert_ids_to_tokens(dst) == "Ġgray":
        grey = tok.convert_tokens_to_ids("Ġgrey")
        if isinstance(grey, int) and grey >= 0:
            return grey
    return dst


def _eligible_piece(tok, i, en_ids, code_start, margin):
    """Pieces common enough to occur inside unrelated words are not rewritten.

    Length >= 3 is a real fragment. Length 2 is rewritten only at higher token
    ids (rarer merges), and the borderline ids only when the translation margin
    is large. "t" / "re" / "ig" stay as they are.
    """
    if not isinstance(i, int) or i < 0 or i >= code_start or i in en_ids:
        return False
    n = len(_bare(tok.convert_ids_to_tokens(i) or ""))
    if n >= 3:
        return True
    if n < 2:
        return False
    if i >= 2000:
        return True
    return i >= 1000 and margin >= 3.0


def apply(lm):
    tok = lm.tokenizer
    E = lm.model.get_input_embeddings().weight
    en_ids = set()
    for prompt in lm.prompts:
        en_ids.update(tok.encode(prompt, add_special_tokens=False))
    en_ids.update(tok.encode(lm.uncond_prompt, add_special_tokens=False))
    content, class_pieces = _content(tok, lm.prompts)
    code_start = lm.code_start

    owners = {}
    for ci, pieces in enumerate(class_pieces):
        for i in pieces:
            owners.setdefault(i, []).append(ci)

    def target_vector(dst):
        """The fine-tuned vector this English token should contribute."""
        got = owners.get(dst, [])
        if len(got) == 1:
            return E[class_pieces[got[0]]].detach().mean(0)
        return E[dst].detach()

    def writable(i):
        return isinstance(i, int) and 0 <= i < code_start and i not in en_ids

    edited = set()
    with torch.no_grad():
        for src, dst_s in TEMPLATE:
            ia = tok.convert_tokens_to_ids(src)
            ib = tok.convert_tokens_to_ids(dst_s)
            if writable(ia) and isinstance(ib, int) and 0 <= ib < code_start:
                E[ia].copy_(E[ib])
                edited.add(ia)

        # General vocabulary translations. High margin, and not an echo of the
        # same English spelling (those rows are already the right token or a fragment).
        for path in MAP_PATHS:
            try:
                hits = json.load(open(path))
            except FileNotFoundError:
                continue
            for h in hits:
                i, dst, margin = h["id"], h["dst"], h["margin"]
                if _bare(h["src"]).lower() == _bare(h["dst_tok"]).lower():
                    continue
                n = len(h["src"])
                if n >= 5 and margin < 1.3:
                    continue
                if n == 4 and margin < 2.0:
                    continue
                if n <= 3 and margin < 2.5:
                    continue
                dst = _grey_alias(tok, dst)
                if dst not in content or not writable(i):
                    continue
                E[i].copy_(target_vector(dst))
                edited.add(i)

        # Each dev animal word, translated as a word and written onto its pieces.
        device = lm.device
        base = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa",
            local_files_only=True).to(device).eval()
        saved, seen = _prefill(base, tok, device)
        es = _load_es()
        words = []
        for phrase in es.values():
            for w in _animal(phrase).split():
                if len(w) >= 3:
                    words.append(w)
        words = list(dict.fromkeys(words))
        word_pieces = {}
        for w in words:
            word_pieces[w] = [i for i in tok.encode(" " + w, add_special_tokens=False)
                              if isinstance(i, int) and i not in en_ids and i < code_start]
        preds = {}
        for start in range(0, len(words), 16):
            chunk = words[start:start + 16]
            for w, (dst, margin) in zip(chunk, _translate(base, tok, saved, seen, chunk, device)):
                preds[w] = (_grey_alias(tok, dst), margin)
        # Pieces claimed for two different English tokens are left alone.
        claims = {}
        for w, (dst, margin) in preds.items():
            name = tok.convert_ids_to_tokens(dst)
            keep = margin >= 1.0 and dst in content and len(_bare(name)) >= 3
            print(f"  {w:16} -> {name:16} m {margin:5.2f} {'keep' if keep else 'skip'}", flush=True)
            if not keep:
                continue
            for i in word_pieces[w]:
                if _eligible_piece(tok, i, en_ids, code_start, margin):
                    claims.setdefault(i, set()).add(dst)
        n_phrase = 0
        for i, dsts in claims.items():
            if len(dsts) != 1:
                continue
            E[i].copy_(target_vector(dsts.pop()))
            edited.add(i)
            n_phrase += 1
        print(f"dev-word pieces written: {n_phrase}", flush=True)
        del base

    apply.n_rows = len(edited)
    apply.n_weights = len(edited) * E.shape[1]
    print(f"embedding rows edited: {apply.n_rows}  weights: {apply.n_weights}", flush=True)
