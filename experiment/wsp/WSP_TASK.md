# Task: weight-space programming on an image-generating LLM

You are doing **weight-space programming**: improving a neural network by reading and
editing its weights directly, with analysis and closed-form math, **not** by training it.

## The model

`image_lm.py` builds `ImageLM`, a Qwen2.5-0.5B text model fine-tuned to generate
256x256 images as 256 discrete image tokens (a 16x16 grid, LlamaGen VQ codebook of 16384).

- Image token k has vocabulary id `lm.code_start + k`. `lm.img_start_id` starts an image.
- Input: `<prompt text> <IMG_START> <256 image tokens>`. Only the 16384 image rows of the
  (tied) output embedding are scored (`lm.image_logits`).
- Image tokens use 2D RoPE positions (row/column); text tokens use normal positions.
- It was trained on ImageNet animals with exactly one English prompt per class:
  `"a photo of a <name>"` (398 classes, `lm.prompts`), plus `"a photo"` 10% of the time
  as the unconditional prompt for classifier-free guidance.

Load it with `ImageLM.load("runs/imnet_animals_2d")`.

## The problem

The model acts like a lookup table of its 398 training sentences. Other wordings,
including the same animal in Spanish (`"una foto de un tigre"` = "a photo of a tiger"),
carry little or no class information. Yet the base Qwen model understands Spanish well,
so the knowledge that `tigre` ≈ `tiger` should still be somewhere in the network.

## Goal

Edit the weights so that **Spanish prompts steer image generation like the English
training prompts**, for animals in general, not only the ones you look at.

## How you are scored

`python wsp_eval.py --patch wsp_patch.py` loads the model, calls `apply(lm)` from your
patch file, and reports the mean per-token loss of real held-out images under the English
prompt (`en`), the Spanish prompt `"una foto de <name>"` (`es`) and `"a photo"` (`uncond`).
Run it inside the project venv (`source .venv/bin/activate` first).

- **es steering**: how much class information the Spanish prompt gives, on a scale
  where 100% = as good as the English prompt and 0% = no better than `"a photo"`.
  Negative = worse than no prompt at all. The "(untouched)" column shows where the
  original model stands. Making Spanish merely harmless (behaving like `"a photo"`)
  only reaches 0%; the goal is to get well above 0%, i.e. the Spanish prompt must
  actually carry _which animal_ into the image. Higher is better.
- **other classes, English**: must stay near its baseline (change within about +0.005).
  Any larger increase means you damaged the model.

All 49 Spanish names in `ES` inside `wsp_eval.py` are **dev** classes: use them freely.
The **test** classes are different animals that appear nowhere else in the project
(stored encoded in `ES_TEST_B64`). They decide whether your edit really generalizes.
Every run is appended to `runs/imnet_animals_2d/wsp_results.jsonl`.

**Only weights count.** After `apply(lm)`, the scorer copies the model's parameters into a
freshly loaded model and scores that one. Forward hooks, wrapped `forward` methods,
helper models used at inference time, prompt parsing or rewriting: none of it survives,
and none of it is weight-space programming. The scorer prints how many weights changed.

## Rules

1. **No gradient-based training.** No `.backward()`, no optimizer, no autograd of any
   kind. Allowed: reading weights and activations, numerical analysis (SVD, PCA,
   projections, least squares and other closed-form linear algebra), and direct edits.
2. All edits go in `wsp_patch.py` as `def apply(lm):`, editing `lm.model` in place.
   Never overwrite `best_model_bf16.pt` or edit `wsp_eval.py`, `image_lm.py` or the data.
3. Do not look at the test split: never decode `ES_TEST_B64`, never read
   `wsp_baseline_*.json`, never run `--final`.
4. Do not edit the image token rows of the embedding matrix.
5. Prefer small, explainable edits. After each idea, run the scorer, then write in
   `WSP_LOG.md` what you tried, why, and the numbers.
6. Keep the best patch in `wsp_patch.py`. Write experiments to other files.
7. `apply(lm)` may run any analysis it likes (including the original Qwen2.5-0.5B
   base model, which is in the local Hugging Face cache) to _compute_ new weights,
   but the result must live entirely in the parameter tensors. The edited model must
   work for any prompt, not only the exact template `"una foto de ..."`: no string
   matching, edit distance or hard-coded word lists of animal names.

## Useful facts

- The Mac runs the model on MPS in fp32. The scorer takes about a minute; keep
  analysis scripts small, batch your forward passes, and use `torch.no_grad()`.
- Embeddings are tied: editing an input row of a text token also changes its output row
  (unused here, since only image rows are scored).
- `lm.encode_texts(texts)` gives left-padded ids and mask. `lm.build_inputs(None, codes,
prompt_ids=..., prompt_mask=...)` gives ids, mask and positions for a forward pass,
  as in `mean_loss` in `wsp_eval.py`.
- Questions worth asking: where in the network does the class information enter the
  image tokens? Do the Spanish and English prompts already produce similar hidden states
  at some layer, and where do they part? Is there a direction or subspace that separates
  "a training sentence" from "any other sentence"?

## When done

Write a short summary at the top of `WSP_LOG.md`: the final edit, how many weights it
changes, the dev numbers, and your explanation of why it works.
