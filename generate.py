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

Needs: pip install torch torchvision transformers==4.51.3 huggingface_hub imageio[ffmpeg] pillow
"""

import argparse
import json
import os
import time

import torch

from image_lm import ImageLM
from media import reveal_video, save_grid
from vq_model import load_vq

p = argparse.ArgumentParser()
p.add_argument("--run", required=True, help="run folder with run_config.json and best_model_bf16.pt")
p.add_argument("--weights", default="best_model_bf16.pt")
p.add_argument("--label", nargs="+", default=["all"], help="label names or indices, or 'all'")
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

lm = ImageLM.load(args.run, weights=args.weights)
vq = load_vq(lm.device)
print(f"device: {lm.device} | labels: {label_names}", flush=True)


def resolve(labels):
    if labels == ["all"]:
        return list(range(len(label_names)))
    return [int(x) if x.isdigit() else label_names.index(x) for x in labels]


def make(labels, cfg, top_k):
    """Generate in batches, return decoded images."""
    imgs = []
    for i in range(0, len(labels), args.batch):
        codes = lm.generate(labels[i:i + args.batch], cfg=cfg, temperature=args.temperature, top_k=top_k)
        imgs += vq.decode_codes(codes)
    return imgs


stamp = time.strftime("%Y%m%d_%H%M%S")
run_name = os.path.basename(os.path.normpath(args.run))

if args.sweep:
    # Rows: cfg values, columns: top_k values. Same label throughout.
    label = resolve(args.label)[0]
    cfgs, top_ks = [2.0, 3.0, 4.0, 6.0], [0, 4000, 1000]
    imgs = []
    for cfg in cfgs:
        for k in top_ks:
            t = time.time()
            imgs += make([label] * 2, cfg, k)
            print(f"cfg {cfg}, top_k {k}: {time.time() - t:.0f}s", flush=True)
    path = os.path.join(args.out, f"{run_name}_sweep_{label_names[label]}_{stamp}.png")
    save_grid(imgs, path, cols=len(top_ks) * 2)
    print(f"saved {path}\nrows: cfg {cfgs} | column pairs: top_k {top_ks} (0 = off)")
else:
    labels = [l for l in resolve(args.label) for _ in range(args.n)]
    t = time.time()
    imgs = make(labels, args.cfg, args.top_k)
    path = os.path.join(args.out, f"{run_name}_cfg{args.cfg}_k{args.top_k}_{stamp}.png")
    save_grid(imgs, path, cols=args.n)
    print(f"saved {path} ({len(imgs)} images, {time.time() - t:.0f}s)")

    if args.video:
        vlabels = resolve(args.label)[:4]
        vpath = os.path.join(args.out, f"{run_name}_drawing_{stamp}.mp4")
        reveal_video(make(vlabels, args.cfg, args.top_k), vpath, grid=lm.grid)
        print(f"saved {vpath}")