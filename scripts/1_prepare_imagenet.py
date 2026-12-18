"""
Build a token dataset from ImageNet-1k (train split). Built once, reused by every run.

  IMAGENET_SUBSET=animals  (default) the 398 animal classes, ~510k images
  IMAGENET_SUBSET=all      all 1000 classes, ~1.28M images
  VIEWS=2                  (default) center crop + mirrored; VIEWS=4 adds a random crop + mirrored

Prompts: "a photo of a <first class name>", e.g. "a photo of a golden retriever".

Access: ImageNet on Hugging Face is gated. Accept the terms on the dataset page
(huggingface.co/datasets/ILSVRC/imagenet-1k; non-commercial research use) and
give the script a token (on Modal: `modal secret create huggingface HF_TOKEN=hf_...`).

The dataset is streamed (nothing big is stored). Work is saved in parts, so a
preempted or interrupted run continues where it stopped. Run on Modal:
    modal run --detach modal_run.py --script 1_prepare_imagenet.py
Output: <WORKSPACE>/datasets/imagenet_<subset>.pt, then point training at it with
    DATA_PATH=/workspace/datasets/imagenet_animals.pt
"""

import os

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

from llmeow.config import WORKSPACE, env

SUBSET = env("IMAGENET_SUBSET", "animals")
VIEWS = env("VIEWS", 2)
OUT_PATH = env("IMAGENET_OUT", f"{WORKSPACE}/datasets/imagenet_{SUBSET}.pt")
PARTS_DIR = OUT_PATH[:-3] + "_parts"
os.makedirs(PARTS_DIR, exist_ok=True)

import glob
import random
import time

import numpy as np
import torch
import torchvision.transforms as T
from datasets import load_dataset
from PIL import Image

from llmeow.vq_model import CODEBOOK, GRID, load_vq

assert SUBSET in ("animals", "all") and VIEWS in (2, 4)


def log(*a):
    print(*a, flush=True)


if os.path.exists(OUT_PATH) and os.environ.get("FORCE") != "1":
    log(f"{OUT_PATH} already exists. Nothing to do (set FORCE=1 to rebuild).")
    raise SystemExit(0)

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
WORKERS = min(8, os.cpu_count() or 2)
BATCH = 64
N_ANIMAL_CLASSES = 398  # ImageNet classes 0..397 are all animals

ds = load_dataset("ILSVRC/imagenet-1k", split="train", streaming=True)
all_names = ds.features["label"].names
keep = list(range(N_ANIMAL_CLASSES)) if SUBSET == "animals" else list(range(len(all_names)))
label_names = [all_names[i].split(",")[0].strip() for i in keep]
PROMPTS = [f"a photo of a {n}" for n in label_names]
log(f"{SUBSET}: {len(keep)} classes, e.g. {PROMPTS[:3]} ... {PROMPTS[-2:]}")

# ---------------------------------------------------------------------------
# Views (same as prepare_data.py)
# ---------------------------------------------------------------------------
to_tensor = T.Compose([T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
center_view = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.LANCZOS), T.CenterCrop(256)])


def random_view(img):
    s = random.randint(256, 320)
    img = T.functional.resize(img, s, interpolation=T.InterpolationMode.LANCZOS)
    return T.RandomCrop(256)(img)


class Stream(torch.utils.data.IterableDataset):
    """Wraps a streamed HF dataset; DataLoader workers each read their own parquet shards."""

    def __init__(self, hf_ds, keep_max):
        self.hf_ds, self.keep_max = hf_ds, keep_max

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        random.seed(1234 + (info.id if info else 0))
        for ex in self.hf_ds:
            y = ex["label"]
            if y >= self.keep_max:          # animals: labels 0..397 only
                continue
            try:
                img = ex["image"].convert("RGB")
            except Exception:
                continue                    # rare unreadable image
            views = [to_tensor(center_view(img))]
            if VIEWS == 4:
                views.append(to_tensor(random_view(img)))
            yield torch.stack(views), y


# ---------------------------------------------------------------------------
# Encode, one part per group of parquet shards (resumable)
# ---------------------------------------------------------------------------
vq = load_vq(DEVICE)
n_groups = max(1, ds.n_shards // WORKERS)
log(f"device: {DEVICE} | {ds.n_shards} shards -> {n_groups} parts | {WORKERS} workers | views: {VIEWS}")
t0, done_images = time.time(), 0

for gi in range(n_groups):
    part_path = os.path.join(PARTS_DIR, f"part_{gi:04d}.pt")
    if os.path.exists(part_path):
        continue
    sub = ds.shard(num_shards=n_groups, index=gi, contiguous=True)
    loader = torch.utils.data.DataLoader(Stream(sub, len(keep)), batch_size=BATCH,
                                         num_workers=min(WORKERS, sub.n_shards))
    codes_l, labels_l = [], []
    for x, y in loader:
        B, V = x.shape[:2]
        v = x.to(DEVICE).reshape(B * V, 3, 256, 256)
        c = vq.encode_images(v).cpu().reshape(B, V, -1)
        f = vq.encode_images(v.flip(-1)).cpu().reshape(B, V, -1)
        per_img = [c[:, 0], f[:, 0]] + ([c[:, 1], f[:, 1]] if V == 2 else [])
        codes_l.append(torch.stack(per_img, 1).to(torch.int16))   # (B, VIEWS, 256)
        labels_l.append(y)

        if gi == 0 and len(codes_l) == 1:  # tokenizer round trip check
            orig = ((v[::V][:4] + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
            rec = vq.decode_codes(c[:4, 0].to(DEVICE))
            check = os.path.join(os.path.dirname(OUT_PATH), f"imagenet_{SUBSET}_roundtrip.png")
            Image.fromarray(np.concatenate(list(orig.permute(0, 2, 3, 1).cpu().numpy()) + rec, axis=1)).save(check)
            log(f"saved {check} (left: original, right: reconstructed)")

    codes = torch.cat(codes_l) if codes_l else torch.zeros(0, VIEWS, GRID * GRID, dtype=torch.int16)
    labels = torch.cat(labels_l) if labels_l else torch.zeros(0, dtype=torch.long)
    torch.save({"codes": codes, "labels": labels}, part_path + ".tmp")
    os.replace(part_path + ".tmp", part_path)
    done_images += len(labels)
    el = time.time() - t0
    log(f"part {gi + 1}/{n_groups}: {len(labels)} images | {done_images} this session | "
        f"{el / 60:.1f}m, ETA {el / (gi + 1) * (n_groups - gi - 1) / 60:.0f}m (rough)")

# ---------------------------------------------------------------------------
# Merge parts into one file in the format train.py expects
# ---------------------------------------------------------------------------
log("Merging parts...")
codes_l, labels_l = [], []
for p in sorted(glob.glob(os.path.join(PARTS_DIR, "part_*.pt"))):
    d = torch.load(p)
    codes_l.append(d["codes"])
    labels_l.append(d["labels"])
codes = torch.cat(codes_l)                    # (N_images, VIEWS, 256)
img_labels = torch.cat(labels_l).long()
n_img = len(img_labels)

data = {
    "version": 2,
    "codes": codes.reshape(n_img * VIEWS, -1),
    "labels": img_labels.repeat_interleave(VIEWS),
    "groups": torch.arange(n_img).repeat_interleave(VIEWS),   # source image id (leak-free val split)
    "label_names": label_names,
    "prompts": PROMPTS,
    "uncond_prompt": "a photo",
    "views_per_image": VIEWS,
    "grid": GRID,
    "codebook": CODEBOOK,
    "vq": "FoundationVision/LlamaGen vq_ds16_c2i.pt",
    "source": f"ILSVRC/imagenet-1k train, subset={SUBSET}",
}
torch.save(data, OUT_PATH + ".tmp")
os.replace(OUT_PATH + ".tmp", OUT_PATH)
log(f"Saved {OUT_PATH}: {n_img} images -> {tuple(data['codes'].shape)} sequences, "
    f"{os.path.getsize(OUT_PATH) / 1e9:.2f} GB")
log("You can now delete the parts folder:", PARTS_DIR)
