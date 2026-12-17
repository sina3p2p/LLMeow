"""
Write one caption per source image of a token dataset (default: ImageNet animals).
One-off job, Modal setup included in this file.

No ImageNet download: the stored VQ codes are decoded back to pictures on the GPU,
resized and normalized on the GPU, and captioned by Florence-2 in large batches.
Only the first view of each image is captioned (the other view is its mirror).

Output: <dataset>_captions.pt = {"captions": [str] * n_images, ...}
Caption i belongs to group i, i.e. to every training sequence with groups == i.
The work is saved in chunks, so a stopped run continues where it left off.

    # quick test first (2048 images, prints speed and sample captions)
    modal run --detach caption_imagenet.py --env "CAPTION_LIMIT=2048 CAPTION_OUT=/workspace/datasets/caption_test.pt"
    # full run
    modal run --detach caption_imagenet.py
    # logs / stop
    modal app logs llm-image-caption -f
    modal app stop llm-image-caption
"""

import shlex
import threading

import modal

app = modal.App("llm-image-caption")
vol = modal.Volume.from_name("animal-ar", create_if_missing=True)

# Own image: Florence-2 needs a newer transformers than the training image pins
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers>=4.57,<5",   # native Florence-2, no trust_remote_code
        "accelerate",
        "pillow",
        "numpy",
    )
    .add_local_file("config.py", "/root/config.py")
    .add_local_file("vq_model.py", "/root/vq_model.py")
)


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,                 # all image work happens on the GPU
    memory=32768,
    timeout=24 * 60 * 60,
    volumes={"/workspace": vol},
    secrets=[modal.Secret.from_name("huggingface")],
    retries=modal.Retries(max_retries=2, initial_delay=10.0),  # resumes from saved chunks
)
def caption(env: str = ""):
    import os
    import sys

    for kv in shlex.split(env):
        k, v = kv.split("=", 1)
        os.environ[k] = v
        print(f"env {k}={v}", flush=True)
    sys.path.insert(0, "/root")

    # Persist finished chunks to the Volume regularly, not only at the end
    stop = threading.Event()

    def committer():
        while not stop.wait(300):
            try:
                vol.commit()
            except Exception as e:
                print("volume commit failed:", e, flush=True)

    threading.Thread(target=committer, daemon=True).start()
    try:
        run_captioning()
    finally:
        stop.set()
        vol.commit()


@app.local_entrypoint()
def main(env: str = ""):
    call = caption.spawn(env)
    print(f"Started captioning ({call.object_id}).")
    print("Follow the logs:  modal app logs llm-image-caption -f")
    print("Stop it:          modal app stop llm-image-caption")


def run_captioning():
    import os

    from config import WORKSPACE, env

    DATA_PATH = env("DATA_PATH", f"{WORKSPACE}/datasets/imagenet_animals.pt")
    MODEL_ID = env("CAPTION_MODEL", "florence-community/Florence-2-base")
    TASK = env("CAPTION_TASK", "<DETAILED_CAPTION>")
    BATCH = env("CAPTION_BATCH", 512)          # halves itself on out-of-memory
    DECODE_BATCH = env("DECODE_BATCH", 64)     # VQ decoder sub-batch (full-res activations are big)
    DECODE_COMPILE = env("DECODE_COMPILE", 1)  # torch.compile the VQ decoder (falls back if it fails)
    MAX_NEW_TOKENS = env("CAPTION_MAX_TOKENS", 80)
    CHUNK = env("CAPTION_CHUNK", 16384)        # images per saved part
    LIMIT = env("CAPTION_LIMIT", 0)            # >0: caption only the first N images
    OUT_PATH = env("CAPTION_OUT", DATA_PATH[:-3] + "_captions.pt")
    PARTS_DIR = OUT_PATH[:-3] + "_parts"

    import glob
    import time

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    from vq_model import GRID, load_vq


    def log(*a):
        print(*a, flush=True)


    if os.path.exists(OUT_PATH) and os.environ.get("FORCE") != "1":
        log(f"{OUT_PATH} already exists. Nothing to do (set FORCE=1 to rebuild).")
        return
    os.makedirs(PARTS_DIR, exist_ok=True)

    assert torch.cuda.is_available(), "captioning needs a GPU"
    DEVICE = "cuda"
    DTYPE = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    # ---------------------------------------------------------------------------
    # Data: first view of every source image
    # ---------------------------------------------------------------------------
    d = torch.load(DATA_PATH, mmap=True)
    V = d.get("views_per_image", 2)
    first = torch.arange(0, len(d["codes"]), V)
    assert torch.equal(d["groups"][first], torch.arange(len(first))), "groups are not laid out as expected"
    codes_all = d["codes"][first].clone()                 # (n_img, 256) int16, small enough for RAM
    labels_all = d["labels"][first].clone()
    label_names = d["label_names"]
    del d
    n_img = len(codes_all) if LIMIT <= 0 else min(LIMIT, len(codes_all))
    n_chunks = (n_img + CHUNK - 1) // CHUNK
    log(f"{n_img} images to caption | {n_chunks} chunks of {CHUNK} | model {MODEL_ID} | task {TASK}")

    # ---------------------------------------------------------------------------
    # Models
    # ---------------------------------------------------------------------------
    vq = load_vq(DEVICE)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Florence2ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=DTYPE).to(DEVICE).eval()
    log(f"Florence dtype {next(model.parameters()).dtype} | attention {model.config._attn_implementation}")

    # VQ decoder fully in bf16 + channels_last (autocast kept GroupNorm in fp32 = slow casts)
    vq.post_quant_conv.to(DTYPE)
    vq.decoder.to(DTYPE).to(memory_format=torch.channels_last)
    decoder = torch.compile(vq.decoder) if DECODE_COMPILE else vq.decoder

    ip = processor.image_processor
    if getattr(ip, "do_center_crop", False) and getattr(ip, "crop_size", None):
        OUT_HW = (ip.crop_size["height"], ip.crop_size["width"])
    else:
        s = ip.size
        OUT_HW = (s["height"], s["width"]) if "height" in s else (s["shortest_edge"],) * 2
    MEAN = torch.tensor(ip.image_mean, device=DEVICE).view(1, 3, 1, 1)
    STD = torch.tensor(ip.image_std, device=DEVICE).view(1, 3, 1, 1)


    @torch.inference_mode()
    def decode(codes):
        """(B, 256) codes -> (B, 3, 256, 256) float in [0, 1] on the GPU."""
        nonlocal decoder
        out = []
        for c in codes.split(DECODE_BATCH):
            q = vq.quantize.lookup(c.to(DEVICE, non_blocking=True).long(), GRID, GRID)
            z = vq.post_quant_conv(q.to(DTYPE).contiguous(memory_format=torch.channels_last))
            try:
                x = decoder(z)
            except Exception as e:          # compile problem: carry on without it
                if decoder is vq.decoder:
                    raise
                log(f"torch.compile failed ({type(e).__name__}: {e}); using the plain decoder")
                decoder = vq.decoder
                x = decoder(z)
            # round to 8-bit like a saved picture, so captions see what a file would show
            out.append(((x.float().clamp(-1, 1) + 1) * 127.5).round() / 255.0)
        return torch.cat(out)


    def to_pixel_values(img01):
        """The processor's resize + rescale + normalize, done on the GPU."""
        x = F.interpolate(img01, size=OUT_HW, mode="bicubic", align_corners=False, antialias=True)
        return ((x.clamp(0, 1) - MEAN) / STD).to(DTYPE)


    def to_pil(img01):
        return [Image.fromarray(a) for a in
                (img01 * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()]


    # The text side is the same for every image: build it once with the real processor,
    # and check that the GPU preprocessing matches the processor's own.
    probe = decode(codes_all[:2])
    ref = processor(text=[TASK] * 2, images=to_pil(probe), return_tensors="pt")
    text_inputs = {k: v[:1].to(DEVICE) for k, v in ref.items() if k != "pixel_values"}
    diff = (to_pixel_values(probe).float().cpu() - ref["pixel_values"].float()).abs()
    log(f"GPU preprocessing vs processor: mean abs diff {diff.mean():.4f} (small, ~0.01, is fine)")


    @torch.inference_mode()
    def caption_batch(img01):
        B = len(img01)
        inputs = {k: v.repeat(B, *[1] * (v.dim() - 1)) for k, v in text_inputs.items()}
        ids = model.generate(**inputs, pixel_values=to_pixel_values(img01),
                             max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1)
        stats["steps"] += ids.shape[1]
        stats["batches"] += 1
        texts = processor.batch_decode(ids, skip_special_tokens=True)
        return [" ".join(t.split()) for t in texts]


    # ---------------------------------------------------------------------------
    # Caption, one chunk at a time (resumable)
    # ---------------------------------------------------------------------------
    t0, done = time.time(), 0
    batch = BATCH
    stats = {"decode": 0.0, "caption": 0.0, "steps": 0, "batches": 0}

    def timed(key, fn, *a):
        torch.cuda.synchronize()
        t = time.time()
        out = fn(*a)
        torch.cuda.synchronize()
        stats[key] += time.time() - t
        return out

    for ci in range(n_chunks):
        part = os.path.join(PARTS_DIR, f"part_{ci:04d}.pt")
        if os.path.exists(part):
            continue
        lo, hi = ci * CHUNK, min((ci + 1) * CHUNK, n_img)
        caps, i = [], lo
        while i < hi:
            j = min(i + batch, hi)
            try:
                img = timed("decode", decode, codes_all[i:j].pin_memory())
                caps += timed("caption", caption_batch, img)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                assert batch > 8, "out of memory even at batch 8"
                batch //= 2
                log(f"out of memory -> batch {batch}")
                continue
            if stats["batches"] <= 3:           # first batches include compile / warm-up
                log(f"  batch {stats['batches']} ({j - i} img): decode {stats['decode']:.1f}s, "
                    f"caption {stats['caption']:.1f}s, generate steps {stats['steps']} so far")
            if done == 0 and i == lo:           # sanity check on the first batch
                path = os.path.join(os.path.dirname(OUT_PATH), "caption_check.png")
                Image.fromarray(np.concatenate([np.asarray(p) for p in to_pil(img[:6])], axis=1)).save(path)
                log(f"saved {path}")
                for k in range(6):
                    log(f"  [{label_names[labels_all[i + k]]}] {caps[k]}")
            i = j
        torch.save({"start": lo, "captions": caps}, part + ".tmp")
        os.replace(part + ".tmp", part)
        done += hi - lo
        el = time.time() - t0
        left = n_img - hi
        log(f"chunk {ci + 1}/{n_chunks} | {done / el:.0f} img/s | {el / 60:.1f}m | "
            f"ETA {left / (done / el) / 60:.0f}m | decode {done / stats['decode']:.0f} img/s, "
            f"caption {done / stats['caption']:.0f} img/s, "
            f"avg generate steps {stats['steps'] / max(stats['batches'], 1):.0f}/{MAX_NEW_TOKENS}")

    # ---------------------------------------------------------------------------
    # Merge
    # ---------------------------------------------------------------------------
    caps = [None] * n_img
    for p in sorted(glob.glob(os.path.join(PARTS_DIR, "part_*.pt"))):
        c = torch.load(p)
        caps[c["start"]:c["start"] + len(c["captions"])] = c["captions"]
    missing = sum(c is None for c in caps)
    assert missing == 0, f"{missing} captions missing (parts from a different CHUNK size?)"

    torch.save({
        "captions": caps,                     # caption i -> every sequence with groups == i
        "model": MODEL_ID,
        "task": TASK,
        "source": DATA_PATH,
        "n_images": n_img,
    }, OUT_PATH + ".tmp")
    os.replace(OUT_PATH + ".tmp", OUT_PATH)
    lens = [len(c.split()) for c in caps]
    log(f"Saved {OUT_PATH}: {n_img} captions, {np.mean(lens):.0f} words on average")