"""
Train a text LLM to generate images on the prepared token dataset.

Settings: config.py (override any of them with environment variables).
On Modal:
    modal run --detach modal_run.py --script train.py --env "RUN_NAME=qwen05b_v2 EPOCHS=5"
    modal run --detach modal_run.py --script train.py --env \
        "RUN_NAME=imnet_animals_2d DATA_PATH=/workspace/datasets/imagenet_animals.pt EPOCHS=2 EVAL_EVERY=2000 SAVE_EVERY=1000 VAL_IMAGES=2000"

Outputs in <WORKSPACE>/runs/<RUN_NAME>/
    samples/            step_XXXXXX.png during training, final_<label>.png at the end
    best_model_bf16.pt  weights with the lowest val loss (what generate.py uses)
    ckpt.pt             full training state; rerunning the same RUN_NAME resumes from it
    metrics.csv         step, epoch, train loss, val loss, lr
    run_config.json     settings + what ImageLM.load() needs
    drawing.mp4         generation video
"""

import json
import math
import os
import time

import torch

from config import RUNS_DIR, Config
from data import load_data
from image_lm import ImageLM
from media import copy_check, reveal_video, save_row
from vq_model import load_vq


def log(*args):
    print(*args, flush=True)


DEVICE = "cuda"
OUT_DIR = os.path.join(RUNS_DIR, Config.RUN_NAME)
SAMPLES_DIR = os.path.join(OUT_DIR, "samples")
os.makedirs(SAMPLES_DIR, exist_ok=True)
torch.manual_seed(Config.SEED)

# ----------------------------------------------------------------------------- setup
data = load_data(Config.DATA_PATH, Config.VAL_IMAGES, DEVICE)
log(f"data: {len(data.train_codes)} train / {len(data.val_codes)} val sequences | labels: {data.label_names}")

vq = load_vq(DEVICE)
log(f"Loading {Config.LLM_ID}...")
lm = ImageLM(Config.LLM_ID, data.prompts, data.uncond_prompt, data.codebook, data.grid,
             device=DEVICE, grad_checkpointing=bool(Config.GRAD_CHECKPOINTING), rope_2d=bool(Config.ROPE_2D))
log(f"params: {lm.num_params() / 1e6:.0f}M | tied embeddings: {lm.tied_embeddings} | "
    f"prompt length: {lm.p_len} | 2D RoPE: {lm.rope_2d}")


def showcase_labels(max_n=8):
    """Labels used for sample images: SHOWCASE names that exist in this dataset, else evenly spaced."""
    n = len(data.label_names)
    if n <= max_n:
        return list(range(n))
    wanted = [w.strip() for w in Config.SHOWCASE.split(",") if w.strip()]
    found = [data.label_names.index(w) for w in wanted if w in data.label_names]
    rest = [int(i * n / max_n) for i in range(max_n)]
    return (found + [i for i in rest if i not in found])[:max_n]


if Config.COMPILE:
    lm.compile_for_training()
    log("torch.compile on: the first training steps (and the first eval) are slow while it compiles")

SHOW = showcase_labels()
log("showcase:", [data.label_names[i] for i in SHOW])

opt = torch.optim.AdamW(lm.model.parameters(), lr=Config.LR,
                        weight_decay=Config.WEIGHT_DECAY, betas=(0.9, 0.95))
steps_per_epoch = len(data.train_codes) // Config.BATCH_SIZE
total_steps = steps_per_epoch * Config.EPOCHS


def lr_at(step):  # linear warmup, then cosine decay to 10%
    if step < Config.WARMUP_STEPS:
        return Config.LR * step / Config.WARMUP_STEPS
    p = (step - Config.WARMUP_STEPS) / max(1, total_steps - Config.WARMUP_STEPS)
    return Config.LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


ckpt_path = os.path.join(OUT_DIR, "ckpt.pt")
best_path = os.path.join(OUT_DIR, "best_model_bf16.pt")
metrics_path = os.path.join(OUT_DIR, "metrics.csv")
step, best_val = 0, float("inf")

if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location=DEVICE)
    lm.model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    step, best_val = ck["step"], ck.get("best_val", float("inf"))
    del ck
    log(f"Resumed at step {step} (best val so far {best_val:.3f})")
else:
    with open(metrics_path, "w") as f:
        f.write("step,epoch,train_loss,val_loss,lr\n")
    with open(os.path.join(OUT_DIR, "run_config.json"), "w") as f:
        json.dump({"config": Config.to_dict(), "model": lm.meta(),
                   "label_names": data.label_names,
                   "train_sequences": len(data.train_codes), "val_sequences": len(data.val_codes),
                   "steps_per_epoch": steps_per_epoch, "total_steps": total_steps}, f, indent=2)


def save_ckpt():
    torch.save({"model": lm.model.state_dict(), "opt": opt.state_dict(), "step": step,
                "best_val": best_val}, ckpt_path + ".tmp")
    os.replace(ckpt_path + ".tmp", ckpt_path)
    log(f"   checkpoint saved (step {step})")


def write_metric(train_loss="", val_loss=""):
    with open(metrics_path, "a") as f:
        f.write(f"{step},{step / steps_per_epoch:.3f},{train_loss},{val_loss},{lr_at(step):.3e}\n")


@torch.no_grad()
def val_loss():
    lm.model.eval()
    bs = Config.BATCH_SIZE  # same batch size as training -> no extra recompiles
    n = len(data.val_codes) // bs * bs
    losses = [lm.loss(data.val_codes[i:i + bs], data.val_labels[i:i + bs]).item()
              for i in range(0, n, bs)]
    lm.model.train()
    return sum(losses) / len(losses)


def sample(tag):
    labels = SHOW * 2 if len(SHOW) <= 5 else SHOW
    save_row(vq.decode_codes(lm.generate(labels, cfg=Config.CFG_SCALE)),
             os.path.join(SAMPLES_DIR, f"{tag}.png"))


# ----------------------------------------------------------------------------- train
log(f"{steps_per_epoch} steps/epoch, {total_steps} total")
lm.model.train()
t0, run, start = time.time(), [], step

while step < total_steps:
    g = torch.Generator().manual_seed(1000 + step // steps_per_epoch)  # same order per epoch on resume
    perm = torch.randperm(len(data.train_codes), generator=g)
    for b in range(step % steps_per_epoch, steps_per_epoch):
        idx = perm[b * Config.BATCH_SIZE:(b + 1) * Config.BATCH_SIZE]
        codes = data.train_codes[idx].to(DEVICE, non_blocking=True)
        labels = data.train_labels[idx].to(DEVICE, non_blocking=True)

        for gr in opt.param_groups:
            gr["lr"] = lr_at(step)
        loss = lm.loss(codes, labels, cfg_dropout=Config.CFG_DROPOUT)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lm.model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        run.append(loss.item())

        if step % Config.LOG_EVERY == 0:
            el = time.time() - t0
            eta = el / (step - start) * (total_steps - step)
            tl = sum(run) / len(run)
            log(f"step {step}/{total_steps} | epoch {step / steps_per_epoch:.1f} | loss {tl:.3f} | "
                f"lr {lr_at(step):.1e} | {el / 60:.0f}m elapsed, ETA {eta / 60:.0f}m")
            write_metric(train_loss=f"{tl:.4f}")
            run = []
        if step % Config.EVAL_EVERY == 0:
            v = val_loss()
            write_metric(val_loss=f"{v:.4f}")
            sample(f"step_{step:06d}")
            if v < best_val:
                best_val = v
                lm.save_weights(best_path)
                log(f"   val loss: {v:.3f}  (new best, saved best_model_bf16.pt)")
            else:
                log(f"   val loss: {v:.3f}  (best {best_val:.3f})")
        if step % Config.SAVE_EVERY == 0:
            save_ckpt()
        if step >= total_steps:
            break

save_ckpt()
v = val_loss()
write_metric(val_loss=f"{v:.4f}")
log(f"Training done. Final val loss: {v:.3f}")
if v < best_val:
    best_val = v
    lm.save_weights(best_path)

# ----------------------------------------------------------------------------- final outputs
lm.load_weights(best_path)   # use the best model, not the last one
log(f"Loaded best model (val loss {best_val:.3f}) for final outputs")

shares = copy_check(lm.generate([SHOW[i % len(SHOW)] for i in range(15)], cfg=Config.CFG_SCALE),
                    data.train_codes)
log("Copy check: closest training sequence shares " + ", ".join(f"{s:.0%}" for s in shares) +
    " of tokens (under ~20% = generating, over 50% = copying)")

log("Generating final samples...")
for cls in SHOW:
    name = data.label_names[cls].replace(" ", "_")
    save_row(vq.decode_codes(lm.generate([cls] * 8, cfg=Config.CFG_SCALE)),
             os.path.join(SAMPLES_DIR, f"final_{name}.png"))

reveal_video(vq.decode_codes(lm.generate(SHOW[:4], cfg=Config.CFG_SCALE)),
             os.path.join(OUT_DIR, "drawing.mp4"), grid=data.grid)
log("All done. Outputs in", OUT_DIR)