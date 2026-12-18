# LLMeow

A small text LLM (Qwen2.5-0.5B) that learns to **see** and **draw** images, while keeping
the languages it already knows. Images are 256 discrete tokens (LlamaGen VQ tokenizer,
16x16 grid), added to the model's vocabulary next to its text tokens.

## Layout

```
llmeow/            the library (imported, never run directly)
  config.py        all settings; each can be overridden with an environment variable
  image_lm.py      the model: Qwen + image tokens, 2D RoPE, losses, generate(), describe()
  vq_model.py      image <-> token tokenizer (LlamaGen VQ-16)
  data.py          token dataset, leak-free train / val split
  prompts.py       varied training prompts, and question/answer pairs about images
  eval_names.py    animal names in Spanish / Persian: answer key for language checks only
  media.py         image grids, drawing videos, copy check

scripts/           what you run, in order
  1_prepare_imagenet.py   ImageNet animal classes -> tokens          (done)
  2_caption_imagenet.py   a caption per image with Florence-2        (done)
  3_prepare_text.py       Wikipedia text in 14 languages, for replay
  4_train.py              training: see (image -> text), draw (text -> image), text replay
  5_generate.py           images from a trained run

modal_run.py       runs any script on a Modal GPU
experiment/        finished side experiments (weight-space programming, old AFHQ data)
datasets/ runs/ generated/   data and outputs (not in git)
```

## Plan

1. `3_prepare_text.py`: build the text replay set once.
2. **Stage 1, see**: from the original Qwen, learn to describe images in text.
3. **Stage 2, draw**: from stage 1, learn to draw from varied English prompts.
4. Check: image quality, unseen wordings, and prompts in other languages (never trained on).

Commands are in the docstrings of `modal_run.py` and `scripts/4_train.py`.

## Running locally

From the project root, with the venv active:

```
python scripts/5_generate.py --run runs/<name> --prompt "a white fox in the snow"
```
