"""
Already run: the captions are on the Volume. Kept so the dataset can be rebuilt.

Write one caption per source image of a token dataset (default: ImageNet animals).
One-off job, Modal setup included in this file.

No ImageNet download: the stored VQ codes are decoded back to pictures on the GPU,
resized and normalized on the GPU, and captioned by Florence-2 in batches.
Only the first view of each image is captioned (the other view is its mirror).

Speed: Florence's step-by-step text generation leaves the GPU idle between small
kernels, so CAPTION_WORKERS processes share the one GPU and fill those gaps.

By default every image gets a caption. CAPTION_PER_CLASS=N captions only N random
images per class (cheaper; training mixes captions with class-name prompts anyway).

Output: <dataset>_captions.pt = {"groups": tensor, "captions": [str], ...}
captions[k] belongs to every training sequence with groups == groups[k].
The work is saved in chunks, so a stopped run continues where it left off.

    # quick speed test
    modal run --detach scripts/2_caption_imagenet.py --env "CAPTION_LIMIT=8192 CAPTION_CHUNK=4096 CAPTION_OUT=/workspace/datasets/caption_bench3.pt"
    # full run
    modal run --detach scripts/2_caption_imagenet.py
    # logs / stop
    modal app logs llm-image-caption -f
    modal app stop llm-image-caption
"""

import os
import shlex
import subprocess
import sys
import threading

# A worker process (started below with --worker) needs no Modal objects
IS_WORKER = __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--worker"

if not IS_WORKER:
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
        .add_local_dir(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "llmeow"),
                       "/root/llmeow", ignore=["**/__pycache__/**"])
    )


def settings():
    from llmeow.config import WORKSPACE, env

    s = dict(
        DATA_PATH=env("DATA_PATH", f"{WORKSPACE}/datasets/imagenet_animals.pt"),
        MODEL_ID=env("CAPTION_MODEL", "florence-community/Florence-2-base"),
        TASK=env("CAPTION_TASK", "<DETAILED_CAPTION>"),
        WORKERS=env("CAPTION_WORKERS", 2),        # processes sharing the GPU
        BATCH=env("CAPTION_BATCH", 128),          # per worker; halves itself on out-of-memory
        DECODE_BATCH=env("DECODE_BATCH", 64),     # VQ decoder sub-batch
        DECODE_COMPILE=env("DECODE_COMPILE", 1),  # torch.compile the VQ decoder (falls back if it fails)
        MAX_NEW_TOKENS=env("CAPTION_MAX_TOKENS", 48),  # ~2 sentences; also keeps training prompts short
        CHUNK=env("CAPTION_CHUNK", 16384),        # images per saved part
        PER_CLASS=env("CAPTION_PER_CLASS", 0),    # images captioned per class (0 = all)
        LIMIT=env("CAPTION_LIMIT", 0),            # >0: caption only the first N selected images
    )
    s["OUT_PATH"] = env("CAPTION_OUT", s["DATA_PATH"][:-3] + "_captions.pt")
    # all images: same folder (and order) as the earlier runs, so their finished chunks count
    s["PARTS_DIR"] = s["OUT_PATH"][:-3] + ("_parts" if s["PER_CLASS"] == 0 else f"_parts_pc{s['PER_CLASS']}")
    return s


def select(labels, S):
    """Source images to caption: PER_CLASS random ones of each class (fixed seed)."""
    import torch

    if S["PER_CLASS"] == 0:                   # all images, in dataset order
        sel = torch.arange(len(labels))
        return sel[:S["LIMIT"]] if S["LIMIT"] > 0 else sel
    perm = torch.randperm(len(labels), generator=torch.Generator().manual_seed(0)).tolist()
    count, sel = {}, []
    for gi in perm:
        y = int(labels[gi])
        if count.get(y, 0) < S["PER_CLASS"]:
            count[y] = count.get(y, 0) + 1
            sel.append(gi)
    if S["LIMIT"] > 0:
        sel = sel[:S["LIMIT"]]
    return torch.tensor(sel)


def clean(t):
    """Collapse spaces; drop a sentence cut off by the token limit."""
    t = " ".join(t.split())
    if t and t[-1] not in ".!?":
        cut = max(t.rfind(". "), t.rfind("! "), t.rfind("? "))
        if cut > 0:
            t = t[:cut + 1]
    return t


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------
# One worker: captions chunks ci with ci % nprocs == rank
# ---------------------------------------------------------------------------
def worker(rank, nprocs):
    import llmeow.config  # noqa: F401  (sets HF_HOME before transformers is imported)
    import time

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    from llmeow.vq_model import GRID, load_vq

    S = settings()
    tag = f"[w{rank}]"
    DEVICE, DTYPE = "cuda", torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    # Data: first view of every source image
    d = torch.load(S["DATA_PATH"], mmap=True)
    V = d.get("views_per_image", 2)
    first = torch.arange(0, len(d["codes"]), V)
    assert torch.equal(d["groups"][first], torch.arange(len(first))), "groups are not laid out as expected"
    codes_all = d["codes"][first].clone()
    labels_all = d["labels"][first].clone()
    label_names = d["label_names"]
    del d
    sel = select(labels_all, S)
    n_img = len(sel)
    CHUNK = S["CHUNK"]
    n_chunks = (n_img + CHUNK - 1) // CHUNK
    mine = [ci for ci in range(n_chunks) if ci % nprocs == rank
            and not os.path.exists(os.path.join(S["PARTS_DIR"], f"part_{ci:04d}.pt"))]
    if not mine:
        log(f"{tag} nothing left to do")
        return

    # Models
    vq = load_vq(DEVICE)
    vq.post_quant_conv.to(DTYPE)
    vq.decoder.to(DTYPE).to(memory_format=torch.channels_last)
    decoder = torch.compile(vq.decoder) if S["DECODE_COMPILE"] else vq.decoder
    processor = AutoProcessor.from_pretrained(S["MODEL_ID"])
    model = Florence2ForConditionalGeneration.from_pretrained(S["MODEL_ID"], dtype=DTYPE).to(DEVICE).eval()

    ip = processor.image_processor
    if getattr(ip, "do_center_crop", False) and getattr(ip, "crop_size", None):
        OUT_HW = (ip.crop_size["height"], ip.crop_size["width"])
    else:
        sz = ip.size
        OUT_HW = (sz["height"], sz["width"]) if "height" in sz else (sz["shortest_edge"],) * 2
    MEAN = torch.tensor(ip.image_mean, device=DEVICE).view(1, 3, 1, 1)
    STD = torch.tensor(ip.image_std, device=DEVICE).view(1, 3, 1, 1)

    @torch.inference_mode()
    def decode(codes):
        """(B, 256) codes -> (B, 3, 256, 256) float in [0, 1] on the GPU."""
        nonlocal decoder
        out = []
        for c in codes.split(S["DECODE_BATCH"]):
            q = vq.quantize.lookup(c.to(DEVICE, non_blocking=True).long(), GRID, GRID)
            z = vq.post_quant_conv(q.to(DTYPE).contiguous(memory_format=torch.channels_last))
            try:
                x = decoder(z)
            except Exception as e:          # compile problem: carry on without it
                if decoder is vq.decoder:
                    raise
                log(f"{tag} torch.compile failed ({type(e).__name__}: {e}); using the plain decoder")
                decoder = vq.decoder
                x = decoder(z)
            # round to 8-bit like a saved picture
            out.append(((x.float().clamp(-1, 1) + 1) * 127.5).round() / 255.0)
        return torch.cat(out)

    def to_pixel_values(img01):
        """The processor's resize + rescale + normalize, done on the GPU."""
        x = F.interpolate(img01, size=OUT_HW, mode="bicubic", align_corners=False, antialias=True)
        return ((x.clamp(0, 1) - MEAN) / STD).to(DTYPE)

    def to_pil(img01):
        return [Image.fromarray(a) for a in
                (img01 * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()]

    # Text side is the same for every image: build it once with the real processor
    probe = decode(codes_all[:2])
    ref = processor(text=[S["TASK"]] * 2, images=to_pil(probe), return_tensors="pt")
    text_inputs = {k: v[:1].to(DEVICE) for k, v in ref.items() if k != "pixel_values"}
    if rank == 0:
        diff = (to_pixel_values(probe).float().cpu() - ref["pixel_values"].float()).abs()
        log(f"Florence dtype {next(model.parameters()).dtype} | "
            f"GPU preprocessing vs processor: mean abs diff {diff.mean():.4f} (~0.01 is fine)")

    stats = {"decode": 0.0, "caption": 0.0, "steps": 0, "batches": 0}

    @torch.inference_mode()
    def caption_batch(img01):
        B = len(img01)
        inputs = {k: v.repeat(B, *[1] * (v.dim() - 1)) for k, v in text_inputs.items()}
        ids = model.generate(**inputs, pixel_values=to_pixel_values(img01),
                             max_new_tokens=S["MAX_NEW_TOKENS"], do_sample=False, num_beams=1)
        stats["steps"] += ids.shape[1]
        stats["batches"] += 1
        return [clean(t) for t in processor.batch_decode(ids, skip_special_tokens=True)]

    def timed(key, fn, *a):
        torch.cuda.synchronize()
        t = time.time()
        out = fn(*a)
        torch.cuda.synchronize()
        stats[key] += time.time() - t
        return out

    log(f"{tag} {len(mine)} chunks to do of {n_chunks} ({n_img} images total)")
    t0, done, batch = time.time(), 0, S["BATCH"]
    for k, ci in enumerate(mine):
        part = os.path.join(S["PARTS_DIR"], f"part_{ci:04d}.pt")
        lo, hi = ci * CHUNK, min((ci + 1) * CHUNK, n_img)
        caps, i = [], lo
        while i < hi:
            j = min(i + batch, hi)
            try:
                img = timed("decode", decode, codes_all[sel[i:j]].pin_memory())
                caps += timed("caption", caption_batch, img)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                assert batch > 8, "out of memory even at batch 8"
                batch //= 2
                log(f"{tag} out of memory -> batch {batch}")
                continue
            if stats["batches"] <= 3:       # first batches include compile / warm-up
                log(f"{tag} batch {stats['batches']} ({j - i} img): decode {stats['decode']:.1f}s, "
                    f"caption {stats['caption']:.1f}s, steps {stats['steps']}, "
                    f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
            if rank == 0 and k == 0 and i == lo:   # sanity check on the first batch
                path = os.path.join(os.path.dirname(S["OUT_PATH"]), "caption_check.png")
                Image.fromarray(np.concatenate([np.asarray(p) for p in to_pil(img[:6])], axis=1)).save(path)
                log(f"saved {path}")
                for m in range(6):
                    log(f"  [{label_names[labels_all[sel[i + m]]]}] {caps[m]}")
            i = j
        torch.save({"start": lo, "groups": sel[lo:hi].clone(), "captions": caps}, part + ".tmp")
        os.replace(part + ".tmp", part)
        done += hi - lo
        el = time.time() - t0
        left = sum(min((c + 1) * CHUNK, n_img) - c * CHUNK for c in mine[k + 1:])
        log(f"{tag} chunk {ci + 1}/{n_chunks} | this worker {done / el:.0f} img/s "
            f"(x{nprocs} workers) | ETA {left / (done / el) / 60:.0f}m | "
            f"decode {done / stats['decode']:.0f} img/s, caption {done / stats['caption']:.0f} img/s, "
            f"avg steps {stats['steps'] / max(stats['batches'], 1):.0f}/{S['MAX_NEW_TOKENS']}")


# ---------------------------------------------------------------------------
# Launch the workers, then merge their parts
# ---------------------------------------------------------------------------
def run_captioning():
    import glob

    import torch

    S = settings()
    if os.path.exists(S["OUT_PATH"]) and os.environ.get("FORCE") != "1":
        log(f"{S['OUT_PATH']} already exists. Nothing to do (set FORCE=1 to rebuild).")
        return
    os.makedirs(S["PARTS_DIR"], exist_ok=True)
    assert torch.cuda.is_available(), "captioning needs a GPU"

    n = S["WORKERS"]
    log(f"model {S['MODEL_ID']} | task {S['TASK']} | {n} workers x batch {S['BATCH']} | "
        f"max {S['MAX_NEW_TOKENS']} tokens")
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", str(r), str(n)])
             for r in range(n)]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"worker exit codes {codes}")

    d = torch.load(S["DATA_PATH"], mmap=True)
    V = d.get("views_per_image", 2)
    sel = select(d["labels"][::V].clone(), S)
    del d
    n_img = len(sel)
    caps = [None] * n_img
    for p in sorted(glob.glob(os.path.join(S["PARTS_DIR"], "part_*.pt"))):
        c = torch.load(p)
        if "groups" not in c:                 # part from an earlier version: contiguous ids
            c["groups"] = torch.arange(c["start"], c["start"] + len(c["captions"]))
        assert torch.equal(c["groups"], sel[c["start"]:c["start"] + len(c["captions"])]), \
            f"{p} does not match the current selection (other CHUNK / PER_CLASS / LIMIT?)"
        caps[c["start"]:c["start"] + len(c["captions"])] = [clean(t) for t in c["captions"]]
    missing = sum(c is None for c in caps)
    assert missing == 0, f"{missing} captions missing"

    torch.save({
        "groups": sel,                        # source image ids that have a caption
        "captions": caps,                     # captions[k] -> every sequence with groups == sel[k]
        "per_class": S["PER_CLASS"],
        "model": S["MODEL_ID"],
        "task": S["TASK"],
        "source": S["DATA_PATH"],
        "n_images": n_img,
    }, S["OUT_PATH"] + ".tmp")
    os.replace(S["OUT_PATH"] + ".tmp", S["OUT_PATH"])
    words = sum(len(c.split()) for c in caps) / n_img
    log(f"Saved {S['OUT_PATH']}: {n_img} captions, {words:.0f} words on average")


if not IS_WORKER:
    @app.function(
        image=image,
        gpu="L40S",
        cpu=4,
        memory=32768,
        timeout=24 * 60 * 60,
        volumes={"/workspace": vol},
        secrets=[modal.Secret.from_name("huggingface")],
        retries=modal.Retries(max_retries=2, initial_delay=10.0),  # resumes from saved chunks
    )
    def caption(env: str = ""):
        for kv in shlex.split(env):
            k, v = kv.split("=", 1)
            os.environ[k] = v
            print(f"env {k}={v}", flush=True)
        sys.path.insert(0, "/root")
        os.environ["PYTHONPATH"] = "/root"       # for the worker processes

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


if IS_WORKER:
    worker(int(sys.argv[2]), int(sys.argv[3]))
