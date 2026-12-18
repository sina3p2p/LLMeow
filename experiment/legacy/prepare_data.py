"""
Build the token dataset ONCE and keep it. Every training run reads this file.

Sources
  - AFHQ (cat / dog / wild animal faces, close-up)        ~15.8k images
  - Oxford-IIIT Pet (cats and dogs, full photos, CC BY-SA)  ~7.4k images

Each image becomes 4 token sequences (256 tokens each):
  center crop, center crop mirrored, random crop, random crop mirrored

Labels (one prompt each). AFHQ and Oxford Pets look different (face close-ups
vs full photos), so they get different prompts instead of being mixed:
  0 cat_face   "a close-up photo of a cat's face"
  1 dog_face   "a close-up photo of a dog's face"
  2 wild_face  "a close-up photo of a wild animal's face"
  3 cat        "a photo of a cat"
  4 dog        "a photo of a dog"

Output: <WORKSPACE>/datasets/animals_v2.pt (override with DATA_PATH)
Run on Modal:  modal run --detach modal_run.py --script prepare_data.py
Rerunning does nothing if the file exists (set FORCE=1 to rebuild).
"""

import os

from llmeow.config import Config  # sets WORKSPACE / HF_HOME

DATA_PATH = Config.DATA_PATH
os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)

import random
import time

import numpy as np
import torch
import torchvision.transforms as T
from datasets import load_dataset
from PIL import Image

from vq_model import CODEBOOK, GRID, load_vq


def log(*a):
    print(*a, flush=True)


if os.path.exists(DATA_PATH) and os.environ.get("FORCE") != "1":
    log(f"{DATA_PATH} already exists. Nothing to do (set FORCE=1 to rebuild).")
    raise SystemExit(0)

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
BATCH = 32          # images per batch (x4 views = 128 sequences)
WORKERS = min(8, os.cpu_count() or 2)

LABEL_NAMES = ["cat_face", "dog_face", "wild_face", "cat", "dog"]
PROMPTS = [
    "a close-up photo of a cat's face",
    "a close-up photo of a dog's face",
    "a close-up photo of a wild animal's face",
    "a photo of a cat",
    "a photo of a dog",
]
UNCOND_PROMPT = "a photo"
SOURCE_NAMES = ["afhq", "oxford_pets"]

# ---------------------------------------------------------------------------
# Image views
# ---------------------------------------------------------------------------
to_tensor = T.Compose([T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
center_view = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.LANCZOS), T.CenterCrop(256)])


def random_view(img):
    """Slight zoom (short side 256..320) + random position. Keeps the animal mostly in frame."""
    s = random.randint(256, 320)
    img = T.functional.resize(img, s, interpolation=T.InterpolationMode.LANCZOS)
    return T.RandomCrop(256)(img)


class Views(torch.utils.data.Dataset):
    def __init__(self, ds, label_fn):
        self.ds, self.label_fn = ds, label_fn

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        ex = self.ds[i]
        img = ex["image"].convert("RGB")
        x = torch.stack([to_tensor(center_view(img)), to_tensor(random_view(img))])
        return x, self.label_fn(ex)


def worker_init(wid):
    random.seed(1234 + wid)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
class MapLabel:
    """Picklable label mapper (works with DataLoader workers on any OS)."""

    def __init__(self, column, mapping):
        self.column, self.mapping = column, mapping

    def __call__(self, ex):
        return self.mapping[ex[self.column]]


def afhq_parts():
    dd = load_dataset("huggan/AFHQ")
    for split, ds in dd.items():
        names = ds.features["label"].names
        mapping = {names.index(n): LABEL_NAMES.index(f"{n}_face") for n in names}
        log(f"AFHQ/{split}: {len(ds)} images, classes {names}")
        yield ds, MapLabel("label", mapping)


def pets_parts():
    dd = load_dataset("timm/oxford-iiit-pet")
    for split, ds in dd.items():
        log(f"Oxford-IIIT Pet/{split}: {len(ds)} images")
        # label_cat_dog: 0 = cat, 1 = dog
        yield ds, MapLabel("label_cat_dog", {0: 3, 1: 4})


# ---------------------------------------------------------------------------
# Encode
# ---------------------------------------------------------------------------
log(f"device: {DEVICE}, workers: {WORKERS}")
vq = load_vq(DEVICE)

all_codes, all_labels, all_groups, group_source = [], [], [], []
next_group = 0
saved_check = False
t0 = time.time()

for src_idx, parts in enumerate([afhq_parts(), pets_parts()]):
    for ds, label_fn in parts:
        loader = torch.utils.data.DataLoader(Views(ds, label_fn), batch_size=BATCH, num_workers=WORKERS,
                                             worker_init_fn=worker_init, shuffle=False)
        for bi, (x, y) in enumerate(loader):
            B = x.shape[0]
            v = x.to(DEVICE).reshape(B * 2, 3, 256, 256)          # [img0 center, img0 random, img1 ...]
            c = vq.encode_images(v).cpu().reshape(B, 2, -1)
            f = vq.encode_images(v.flip(-1)).cpu().reshape(B, 2, -1)
            codes = torch.stack([c[:, 0], f[:, 0], c[:, 1], f[:, 1]], 1)  # (B, 4, 256)

            groups = torch.arange(next_group, next_group + B)
            next_group += B
            all_codes.append(codes.reshape(B * 4, -1).to(torch.int16))
            all_labels.append(y.repeat_interleave(4))
            all_groups.append(groups.repeat_interleave(4))
            group_source += [src_idx] * B

            if not saved_check:  # tokenizer round trip on the first images
                orig = ((v[:8:2] + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
                orig = list(orig.permute(0, 2, 3, 1).cpu().numpy())
                rec = vq.decode_codes(c[:4, 0].to(DEVICE))
                check_path = os.path.join(os.path.dirname(DATA_PATH), "vq_roundtrip.png")
                Image.fromarray(np.concatenate(orig + rec, axis=1)).save(check_path)
                log(f"saved {check_path} (left 4: original, right 4: reconstructed)")
                saved_check = True

            if bi % 50 == 0:
                log(f"  {SOURCE_NAMES[src_idx]}: batch {bi}/{len(loader)} | "
                    f"{next_group} images total | {(time.time() - t0) / 60:.1f}m")

data = {
    "version": 2,
    "codes": torch.cat(all_codes),                 # (N, 256) int16
    "labels": torch.cat(all_labels),               # (N,) int64
    "groups": torch.cat(all_groups),               # (N,) source image id, for a leak-free val split
    "group_source": torch.tensor(group_source),    # (num_images,) index into source_names
    "source_names": SOURCE_NAMES,
    "label_names": LABEL_NAMES,
    "prompts": PROMPTS,
    "uncond_prompt": UNCOND_PROMPT,
    "views_per_image": 4,
    "grid": GRID,
    "codebook": CODEBOOK,
    "vq": "FoundationVision/LlamaGen vq_ds16_c2i.pt",
}
torch.save(data, DATA_PATH + ".tmp")
os.replace(DATA_PATH + ".tmp", DATA_PATH)

counts = torch.bincount(data["labels"], minlength=len(LABEL_NAMES)).tolist()
log(f"Saved {DATA_PATH}: {tuple(data['codes'].shape)} sequences from {next_group} images, "
    f"{os.path.getsize(DATA_PATH) / 1e6:.0f} MB")
log("sequences per label:", dict(zip(LABEL_NAMES, counts)))
log(f"done in {(time.time() - t0) / 60:.1f}m")