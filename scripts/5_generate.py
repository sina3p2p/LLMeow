"""
Generate images with a trained run. Works on a Mac (Apple GPU), CPU, or CUDA.

First download the run (two files are enough):
    modal volume get animal-ar runs/qwen05b_v2/run_config.json runs/qwen05b_v2/
    modal volume get animal-ar runs/qwen05b_v2/best_model_bf16.pt runs/qwen05b_v2/

Then:
    python generate.py --run runs/qwen05b_v2 --label cat_face --n 8
    python generate.py --run runs/qwen05b_v2 --label all --n 4 --cfg 3 --top-k 2000
    python generate.py --run runs/qwen05b_v2 --label cat_face dog_face wild_face --video
    python generate.py --run runs/qwen05b_v2 --sweep          # compare sampling settings
    python generate.py --run runs/imnet_animals_2d --list     # see all label names
    python generate.py --run runs/imnet_animals_2d --label "golden retriever" flamingo --n 4
    python generate.py --run runs/imnet_animals_2d --prompt "a photo of a puppy" "عکس یک روباه" --n 4

Needs: pip install torch torchvision transformers==4.51.3 huggingface_hub imageio[ffmpeg] pillow
"""

import argparse
import json
import os
import time

import torch

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

from llmeow.image_lm import ImageLM
from llmeow.media import reveal_video, save_grid
from llmeow.vq_model import load_vq

p = argparse.ArgumentParser()
p.add_argument("--run", required=True, help="run folder with run_config.json and best_model_bf16.pt")
p.add_argument("--weights", default="best_model_bf16.pt")
p.add_argument("--label", nargs="+", default=["all"],
               help="label names (quote names with spaces) or indices, or 'all'")
p.add_argument("--list", action="store_true", help="print the label names and exit")
p.add_argument("--prompt", nargs="+", default=None,
               help="free-text prompts instead of labels, in any language "
                    "(e.g. 'a photo of a puppy' 'عکس یک روباه'). Training used 'a photo of a <name>'.")
p.add_argument("--n", type=int, default=4, help="images per label")
p.add_argument("--cfg", type=float, default=4.0, help="guidance scale (try 2-6)")
p.add_argument("--temperature", type=float, default=1.0)
p.add_argument("--top-k", type=int, default=0, help="0 = off; try 1000-4000")
p.add_argument("--seed", type=int, default=None)
p.add_argument("--batch", type=int, default=8, help="images generated at once")
p.add_argument("--video", action="store_true", help="also save a patch-by-patch drawing video")
p.add_argument("--sweep", action="store_true", help="grid of cfg x top_k settings for one label")
p.add_argument("--out", default="generated")
args = p.parse_args()

if args.seed is not None:
    torch.manual_seed(args.seed)
os.makedirs(args.out, exist_ok=True)

with open(os.path.join(args.run, "run_config.json")) as f:
    label_names = json.load(f)["label_names"]
if args.list:
    for i, n in enumerate(label_names):
        print(i, n)
    raise SystemExit(0)

lm = ImageLM.load(args.run, weights=args.weights)
vq = load_vq(lm.device)
print(f"device: {lm.device} | labels: {label_names}", flush=True)


def resolve(labels):
    if labels == ["all"]:
        return list(range(len(label_names)))
    out = []
    for x in labels:
        if x.isdigit():
            out.append(int(x))
        elif x in label_names:
            out.append(label_names.index(x))
        else:
            raise SystemExit(f"'{x}' is not a training label (see --list). For free text use --prompt.")
    return out


def make(items, cfg, top_k):
    """items: label indices, or prompt strings. Generates in batches, returns decoded images."""
    imgs = []
    for i in range(0, len(items), args.batch):
        chunk = items[i:i + args.batch]
        if isinstance(chunk[0], str):
            codes = lm.generate(prompts=chunk, cfg=cfg, temperature=args.temperature, top_k=top_k)
        else:
            codes = lm.generate(chunk, cfg=cfg, temperature=args.temperature, top_k=top_k)
        imgs += vq.decode_codes(codes)
    return imgs


def safe_name(text, n=40):
    keep = "".join(c if c.isalnum() or c in " -_" else "" for c in text).strip().replace(" ", "_")
    return keep[:n] or "prompt"


stamp = time.strftime("%Y%m%d_%H%M%S")
run_name = os.path.basename(os.path.normpath(args.run))

if args.sweep:
    # Rows: cfg values, columns: top_k values. Same label (or prompt) throughout.
    if args.prompt:
        item, tag = args.prompt[0], safe_name(args.prompt[0])
    else:
        item = resolve(args.label)[0]
        tag = safe_name(label_names[item])
    cfgs, top_ks = [2.0, 3.0, 4.0, 6.0], [0, 4000, 1000]
    imgs = []
    for cfg in cfgs:
        for k in top_ks:
            t = time.time()
            imgs += make([item] * 2, cfg, k)
            print(f"cfg {cfg}, top_k {k}: {time.time() - t:.0f}s", flush=True)
    path = os.path.join(args.out, f"{run_name}_sweep_{tag}_{stamp}.png")
    save_grid(imgs, path, cols=len(top_ks) * 2)
    print(f"saved {path}\nrows: cfg {cfgs} | column pairs: top_k {top_ks} (0 = off)")
else:
    if args.prompt:
        for pr in args.prompt:
            print(f"prompt: {pr}")
        labels = [pr for pr in args.prompt for _ in range(args.n)]
    else:
        labels = [l for l in resolve(args.label) for _ in range(args.n)]
    t = time.time()
    imgs = make(labels, args.cfg, args.top_k)
    path = os.path.join(args.out, f"{t}.png")
    save_grid(imgs, path, cols=args.n)
    print(f"saved {path} ({len(imgs)} images, {time.time() - t:.0f}s)")

    if args.video:
        vlabels = args.prompt[:4] if args.prompt else resolve(args.label)[:4]
        vpath = os.path.join(args.out, f"{run_name}_drawing_{stamp}.mp4")
        reveal_video(make(vlabels, args.cfg, args.top_k), vpath, grid=lm.grid)
        print(f"saved {vpath}")
