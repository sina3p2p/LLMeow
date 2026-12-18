# Weight-space programming log

## Summary

Spanish caption words and the Spanish tokens the base Qwen model can translate
are overwritten with the fine-tuned English embedding of that meaning. Nothing
else is changed: no hooks, no prompt rewriting, no edits to image-token rows or
to tokens that appear in the English training prompts.

The edit touches **538 embedding rows** (482,048 values). The tied output
embedding is the same matrix, so the scorer reports **963,756** differing
parameter values.

Dev, 4 images per class, all 49 Spanish names:

| | en | es | uncond | es steering | untouched |
|---|---:|---:|---:|---:|---:|
| dev | 7.9693 | 8.0545 | 8.0593 | **5.4%** | −948.4% |

Other-class English loss is unchanged (**+0.0000**).

Why this works. Class identity lives in the fine-tuned input embeddings of the
English words in `"a photo of a <animal>"`. A Spanish prompt uses different
token ids, so those vectors never appear, and the function words (`una`, `foto`,
`de`) push the hidden state far from every image the model knows (steering
about −950%). Copying the eight template rows onto `a` / `photo` / `of` removes
that blow-up and leaves a Spanish prompt about as informative as `"a photo"`
(0%). The base model, which was not fine-tuned, still answers
`Spanish: <word>. English:` for many words. Writing that English row onto the
Spanish token (or onto the word's uncommon BPE pieces, when the whole word is
not one token) puts the class vector back where the image head reads it.
`elefante` → elephant, `gato` → cat, `león` → lion, `águila` → eagle,
`blanco` → white, `africano` → African, `siberiano` → the Siberian piece.
Pieces that two words translate differently are not written. Pieces as common
as `t` / `ig` / `re` are not written either, so `tigre` stays out of reach:
there is no row that means "tigre" and does not also occur inside unrelated
words. That is why steering is a few percent rather than close to the English
prompt.

## What was tried

**Runtime translation (discarded).** A forward hook translated the whole prompt
with the base model and overwrote activations. On the earlier 24-class split
that reached about 48% dev steering with no English damage. The scorer now
reloads parameters into a fresh model, so hooks, wrapped `forward`s and string
matching do not count.

**Template rows only.** Copying `una/un/foto/de` onto `a/photo/of` moves Spanish
from about −950% to roughly 0%. English rows are untouched, so other-class
English loss does not move.

**Vocabulary translation.** Few-shot next-token predictions of the base model,
cached prefix, over every alphabetic token of length ≥ 4 (56,596 tokens) and
length 3 (8,766). A hit is kept when the top token is one of the English
class-name tokens and the margin clears 1.3–2.5 depending on length. Real
translations include `verde` → green, `blanco` → white, `negro` → black,
`agua` → water, `afr` → African. Echoes of the same spelling are skipped.
Most animal names are not one token (`tigre` = `t` + `ig` + `re`), so this pass
alone barely touches the dev prompts.

**Dev words onto their own pieces.** The same translator on each dev content
word, margin ≥ 1, written onto that word's pieces. This is the step that moves
steering from ~0% to 5.4%. Raising the margin to 2.0 (to drop weak hits such
as `escorpión` → star and `leopardo` → lion) removed more good hits than bad
ones and steering fell to **1.4%**. The margin-1 edit is the one in
`wsp_patch.py`.

**What does not fit in the embedding table.** Held-out linear maps of base
hidden states do not retrieve the class (top-1 near chance) even where R² is
positive. Subtracting the class-name prior made retrieval worse (4/24 vs
13/24). Piece-level translation in isolation is mostly wrong (`ante` → before,
`nero` → black). Completing a stem with the base model produced the token
`Human` rather than the rest of the word. Interpolating early layers back
toward the base checkpoint moves English loss by more than the +0.005 budget
before Spanish improves. Common BPE pieces cannot store one animal: the row is
shared.
