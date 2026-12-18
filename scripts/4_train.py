"""
Teach a text LLM to see and to draw, without losing its language.

Three tasks, picked at random every step (TASK_MIX in config.py):
    i2t   describe: image tokens -> caption text      (learns what things look like, in words)
    t2i   draw:     varied prompt -> image tokens     (captions, templates, synonyms, some Spanish)
    text  replay:   plain Wikipedia text, ~14 languages (keeps the languages it knows)

Stage 1, start from the original Qwen and learn to see:
    modal run --detach modal_run.py --script 4_train.py --env "RUN_NAME=stage1_see \
        DATA_PATH=/workspace/datasets/imagenet_animals.pt TASK_MIX=i2t:0.8,text:0.2 \
        MAX_STEPS=8000 EVAL_EVERY=1000 SAVE_EVERY=1000 VAL_IMAGES=2000"
Stage 2, start from stage 1 and learn to draw (keeping the other two tasks):
    modal run --detach modal_run.py --script 4_train.py --env "RUN_NAME=stage2_draw \
        DATA_PATH=/workspace/datasets/imagenet_animals.pt TASK_MIX=t2i:0.6,i2t:0.2,text:0.2 \
        INIT_FROM=/workspace/runs/stage1_see/best_model_bf16.pt MAX_STEPS=30000 \
        EVAL_EVERY=2000 SAVE_EVERY=1000 VAL_IMAGES=2000"

Every eval also scores the language: perplexity on held-out text in every replay language
(the first eval, at step 0, is the starting model), and for drawing how well an unseen
English wording and Spanish / Persian prompts (never trained on) steer the image.

Outputs in <WORKSPACE>/runs/<RUN_NAME>/: best_model_bf16.pt (EMA), ckpt.pt (resume),
metrics.csv, run_config.json, samples/.
"""

import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import torch  # noqa: E402

from llmeow.config import RUNS_DIR, Config  # noqa: E402
from llmeow.data import load_data  # noqa: E402
from llmeow.eval_names import EVAL_LANGS  # noqa: E402
from llmeow.image_lm import ImageLM  # noqa: E402
from llmeow.media import copy_check, reveal_video, save_row  # noqa: E402
from llmeow.prompts import EN_HELDOUT, AnswerMixer, PromptMixer, en_prompt, fit_to_length  # noqa: E402
from llmeow.vq_model import load_vq  # noqa: E402


def log(*args):
    print(*args, flush=True)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = os.path.join(RUNS_DIR, Config.RUN_NAME)
SAMPLES_DIR = os.path.join(OUT_DIR, "samples")
os.makedirs(SAMPLES_DIR, exist_ok=True)
torch.manual_seed(Config.SEED)
PL, BS = Config.PROMPT_LEN, Config.BATCH_SIZE
MIX = {k: float(v) for k, v in (kv.split(":") for kv in Config.TASK_MIX.split(","))}
assert set(MIX) <= {"t2i", "i2t", "text"} and sum(MIX.values()) > 0, f"bad TASK_MIX {Config.TASK_MIX}"
DRAW = MIX.get("t2i", 0) > 0

# ----------------------------------------------------------------------------- data
data = load_data(Config.DATA_PATH, Config.VAL_IMAGES, DEVICE)
log(f"data: {len(data.train_codes)} train / {len(data.val_codes)} val sequences, {len(data.label_names)} labels")
log(f"tasks: {MIX}")

def clean_caption(t):
    """Collapse spaces; drop a last sentence that the caption length limit cut off."""
    t = " ".join(t.split())
    if t and t[-1] not in ".!?":
        cut = max(t.rfind(". "), t.rfind("! "), t.rfind("? "))
        if cut > 0:
            t = t[:cut + 1]
    return t


captions = None
cap_path = Config.CAPTIONS_PATH or Config.DATA_PATH[:-3] + "_captions.pt"
if Config.CAPTIONS_PATH != "none" and os.path.exists(cap_path):
    c = torch.load(cap_path)
    n_groups = int(max(data.train_groups.max(), data.val_groups.max())) + 1
    captions = [None] * n_groups
    cap_groups = c["groups"].tolist() if "groups" in c else range(len(c["captions"]))  # older files: in order
    for g, t in zip(cap_groups, c["captions"]):
        captions[g] = clean_caption(t)
    log(f"captions: {sum(x is not None for x in captions)} of {n_groups} source images ({cap_path})")
else:
    log("captions: none (class names only)")

text = None
if MIX.get("text", 0) > 0:
    if not os.path.exists(Config.TEXT_PATH):
        raise FileNotFoundError(f"{Config.TEXT_PATH} not found. Run prepare_text.py first.")
    t = torch.load(Config.TEXT_PATH)
    VAL_CHUNKS = 128
    text = {lang: (x[:-VAL_CHUNKS].long(), x[-VAL_CHUNKS:].long())
            for lang, x in t["langs"].items() if len(x) > 2 * VAL_CHUNKS}
    OTHER_LANGS = [k for k in text if k != "en"]
    log("text replay: " + ", ".join(f"{k} {len(v[0])}" for k, v in text.items()) + " chunks")


def imagenet_synonyms(label_names):
    """{label: [name, synonym, ...]} from the ImageNet class list, if it can be read."""
    try:
        from datasets import load_dataset_builder
        full = load_dataset_builder("ILSVRC/imagenet-1k").info.features["label"].names
    except Exception as e:
        log(f"synonyms: not available ({type(e).__name__}); class names only")
        return {}
    out = {}
    for i, name in enumerate(label_names):
        parts = [p.strip() for p in full[i].split(",")] if i < len(full) else []
        if parts and parts[0] == name:   # labels are ImageNet ids 0..397 (prepare_imagenet.py)
            out[i] = parts
    log(f"synonyms: {sum(len(v) > 1 for v in out.values())} classes have synonyms")
    return out


synonyms = imagenet_synonyms(data.label_names) if DRAW else {}
UNCOND = Config.UNCOND_PROMPT
prompts = PromptMixer(data.label_names, UNCOND, captions, synonyms,
                      p_uncond=Config.CFG_DROPOUT, p_caption=Config.P_CAPTION,
                      p_synonym=Config.P_SYNONYM, seed=Config.SEED)
answers = AnswerMixer(data.label_names, captions, seed=Config.SEED)
if DRAW:
    log("example prompts:", prompts.sample(data.train_labels[:6], data.train_groups[:6]))
if MIX.get("i2t", 0) > 0:
    log("example Q/A:", list(zip(*answers.sample(data.train_labels[:3], data.train_groups[:3]))))

# ----------------------------------------------------------------------------- model
vq = load_vq(DEVICE)
log(f"Loading {Config.LLM_ID}...")
lm = ImageLM(Config.LLM_ID, data.prompts, UNCOND, data.codebook, data.grid,
             device=DEVICE, grad_checkpointing=bool(Config.GRAD_CHECKPOINTING), rope_2d=bool(Config.ROPE_2D))
if Config.INIT_FROM:
    lm.load_weights(Config.INIT_FROM)
    log(f"initialized from {Config.INIT_FROM}")
log(f"params: {lm.num_params() / 1e6:.0f}M | 2D RoPE: {lm.rope_2d}")

if Config.COMPILE:
    lm.compile_for_training()
    log("torch.compile on: the first steps of each task (and the first eval) are slow while it compiles")

SHOW = [data.label_names.index(w.strip()) for w in Config.SHOWCASE.split(",")
        if w.strip() in data.label_names][:8]
TEXT_PROMPTS = [p for p in Config.SAMPLE_PROMPTS.split("|") if p.strip()][:8]

# No weight decay on embeddings (they hold the language) or on norms / biases
decay, no_decay = [], []
for n, p in lm.model.named_parameters():
    (no_decay if p.ndim < 2 or "embed" in n or "norm" in n else decay).append(p)
opt = torch.optim.AdamW([{"params": decay, "weight_decay": Config.WEIGHT_DECAY},
                         {"params": no_decay, "weight_decay": 0.0}], lr=Config.LR, betas=(0.9, 0.95))
params = decay + no_decay
steps_per_epoch = len(data.train_codes) // BS
total_steps = Config.MAX_STEPS or steps_per_epoch * Config.EPOCHS


def lr_at(step):  # linear warmup, then cosine decay to 10%
    if step < Config.WARMUP_STEPS:
        return Config.LR * step / Config.WARMUP_STEPS
    p = (step - Config.WARMUP_STEPS) / max(1, total_steps - Config.WARMUP_STEPS)
    return Config.LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


# EMA of the weights: a smoothed copy, usually a little cleaner than the raw weights
ema = [p.detach().clone() for p in params] if Config.EMA_DECAY > 0 else None


def ema_update(step):
    if ema is not None:
        d = min(Config.EMA_DECAY, (1 + step) / (10 + step))
        torch._foreach_lerp_(ema, [p.detach() for p in params], 1 - d)


class use_ema:
    """with use_ema(): ... runs with the EMA weights, then puts the raw ones back."""
    def __enter__(self):
        if ema is not None:
            self.raw = [p.detach().clone() for p in params]
            torch._foreach_copy_([p.data for p in params], ema)

    def __exit__(self, *a):
        if ema is not None:
            torch._foreach_copy_([p.data for p in params], self.raw)
            del self.raw


# ----------------------------------------------------------------------------- resume / files
ckpt_path = os.path.join(OUT_DIR, "ckpt.pt")
best_path = os.path.join(OUT_DIR, "best_model_bf16.pt")
metrics_path = os.path.join(OUT_DIR, "metrics.csv")
METRICS = (["i2t_val"] + [f"ppl_{k}" for k in (text or {})] +
           ["val_label", "val_caption", "val_uncond", "en_heldout"] + [f"steer_{k}" for k in EVAL_LANGS])
step, best_val, resumed = 0, float("inf"), False

if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location=DEVICE)
    lm.model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    if ema is not None and ck.get("ema") is not None:
        torch._foreach_copy_(ema, [t.to(DEVICE) for t in ck["ema"]])
    step, best_val, resumed = ck["step"], ck.get("best_val", float("inf")), True
    del ck
    log(f"Resumed at step {step} (best so far {best_val:.3f})")
else:
    with open(metrics_path, "w") as f:
        f.write("step,epoch,task,train_loss," + ",".join(METRICS) + ",lr\n")
    with open(os.path.join(OUT_DIR, "run_config.json"), "w") as f:
        json.dump({"config": Config.to_dict(), "model": lm.meta(),
                   "label_names": data.label_names, "synonyms": synonyms,
                   "train_sequences": len(data.train_codes), "val_sequences": len(data.val_codes),
                   "steps_per_epoch": steps_per_epoch, "total_steps": total_steps}, f, indent=2)
rng = random.Random(Config.SEED + step)          # task choice and text batches
prompts.rng.seed(Config.SEED + step)
answers.rng.seed(Config.SEED + step + 1)
gen = torch.Generator().manual_seed(Config.SEED + step)   # image batches


def save_ckpt():
    torch.save({"model": lm.model.state_dict(), "opt": opt.state_dict(), "step": step,
                "best_val": best_val, "ema": ema}, ckpt_path + ".tmp")
    os.replace(ckpt_path + ".tmp", ckpt_path)
    log(f"   checkpoint saved (step {step})")


def write_metric(task="", train_loss="", m=None):
    m = m or {}
    vals = ",".join(f"{m[k]:.4f}" if k in m else "" for k in METRICS)
    with open(metrics_path, "a") as f:
        f.write(f"{step},{step / steps_per_epoch:.3f},{task},{train_loss},{vals},{lr_at(step):.3e}\n")


# ----------------------------------------------------------------------------- one step per task
def image_batch():
    idx = torch.randint(len(data.train_codes), (BS,), generator=gen)
    return idx, data.train_codes[idx].to(DEVICE, non_blocking=True)


def step_t2i():
    idx, codes = image_batch()
    texts = fit_to_length(prompts.sample(data.train_labels[idx], data.train_groups[idx]), lm.tokenizer, PL)
    return lm.loss_texts(codes, *lm.encode_texts(texts, length=PL))


def step_i2t():
    idx, codes = image_batch()
    q, a = answers.sample(data.train_labels[idx], data.train_groups[idx])
    return lm.i2t_loss(codes, *lm.encode_qa(q, a, Config.I2T_LEN))


def step_text():
    lang = "en" if not OTHER_LANGS or rng.random() < Config.TEXT_EN_SHARE else rng.choice(OTHER_LANGS)
    pool = text[lang][0]
    ids = pool[[rng.randrange(len(pool)) for _ in range(Config.TEXT_BATCH)]].to(DEVICE)
    return lm.text_loss(ids)


STEP_FN = {"t2i": step_t2i, "i2t": step_i2t, "text": step_text}
TASKS, WEIGHTS = list(MIX), list(MIX.values())

# ----------------------------------------------------------------------------- eval
vg = data.val_groups
first = torch.ones(len(vg), dtype=torch.bool)
first[1:] = vg[1:] != vg[:-1]                       # one view per val image
V_CODES = data.val_codes[first.to(DEVICE)]
V_LABELS, V_GROUPS = data.val_labels[first.to(DEVICE)].tolist(), vg[first].tolist()
names = data.label_names
# other languages, measured only: label -> name in that language
OTHER = {lang: (tmpl, {names.index(n): v for n, v in table.items() if n in names})
         for lang, (tmpl, table) in EVAL_LANGS.items()}


@torch.no_grad()
def per_image(texts, idx):
    """(len(idx),) loss of val images idx under prompt texts, in full batches (fixed shapes)."""
    out = []
    for i in range(0, len(idx), BS):
        j, t, n = idx[i:i + BS], texts[i:i + BS], len(idx[i:i + BS])
        if n < BS:                                  # pad the last batch, drop the padding after
            j, t = j + [j[-1]] * (BS - n), t + [t[-1]] * (BS - n)
        ids, mask = lm.encode_texts(fit_to_length(t, lm.tokenizer, PL), length=PL)
        out.append(lm.loss_texts(V_CODES[j], ids, mask, per_sequence=True)[:n])
    return torch.cat(out)


def steer(x, lab, unc, idx):
    """100% = prompt as useful as the training prompt, 0% = no better than "a photo"."""
    i = torch.tensor(idx, device=lab.device)
    gain = (unc[i] - lab[i]).mean()
    return (100 * (unc[i] - x).mean() / gain).item() if gain > 1e-6 else float("nan")


@torch.no_grad()
def evaluate():
    lm.model.eval()
    m = {}
    if text:
        for lang, (_, val) in text.items():
            losses = [lm.text_loss(val[i:i + Config.TEXT_BATCH].to(DEVICE)).item()
                      for i in range(0, len(val) - Config.TEXT_BATCH + 1, Config.TEXT_BATCH)]
            m[f"ppl_{lang}"] = math.exp(sum(losses) / len(losses))
    if MIX.get("i2t", 0) > 0 and captions:
        losses = []
        for i in range(0, len(V_CODES) // BS * BS, BS):
            caps = [captions[g] or f"A photo of {names[y]}." for g, y in zip(V_GROUPS[i:i + BS], V_LABELS[i:i + BS])]
            ids, att, lmask = lm.encode_qa(["Describe this image.\n"] * BS, caps, Config.I2T_LEN)
            losses.append(lm.i2t_loss(V_CODES[i:i + BS], ids, att, lmask).item())
        m["i2t_val"] = sum(losses) / len(losses)
    if DRAW:
        all_i = list(range(len(V_CODES)))
        lab = per_image([data.prompts[y] for y in V_LABELS], all_i)
        unc = per_image([UNCOND] * len(all_i), all_i)
        cap = per_image([(captions[g] if captions and captions[g] else data.prompts[y])
                         for g, y in zip(V_GROUPS, V_LABELS)], all_i)
        held = per_image([en_prompt(EN_HELDOUT, names[y]) for y in V_LABELS], all_i)
        m.update(val_label=lab.mean().item(), val_caption=cap.mean().item(),
                 val_uncond=unc.mean().item(), en_heldout=steer(held, lab, unc, all_i))
        for lang, (tmpl, table) in OTHER.items():
            idx = [i for i in all_i if V_LABELS[i] in table]
            if idx:
                x = per_image([tmpl.format(n=table[V_LABELS[i]]) for i in idx], idx)
                m[f"steer_{lang}"] = steer(x, lab, unc, idx)
    lm.model.train()
    return m


def score_of(m):
    """Model selection: drawing losses when drawing is trained, else the describe loss."""
    if DRAW:
        return (m["val_label"] + m["val_caption"]) / 2
    return m.get("i2t_val", float("inf"))


def show(m):
    def f(k, v):
        if k == "en_heldout" or k.startswith("steer_"):
            return f"{k} {v:.0f}%"
        return f"{k} {v:.1f}" if k.startswith("ppl_") else f"{k} {v:.3f}"
    return " | ".join(f(k, v) for k, v in m.items())


SHOW_VAL = list(range(0, len(V_CODES), max(1, len(V_CODES) // 6)))[:6]


def sample(tag):
    if MIX.get("i2t", 0) > 0:
        for i, d in zip(SHOW_VAL, lm.describe(V_CODES[SHOW_VAL])):
            log(f"   [{names[V_LABELS[i]]}] {d}")
    if DRAW:
        if SHOW:
            save_row(vq.decode_codes(lm.generate(SHOW, cfg=Config.CFG_SCALE)),
                     os.path.join(SAMPLES_DIR, f"{tag}.png"))
        save_row(vq.decode_codes(lm.generate(prompts=TEXT_PROMPTS, cfg=Config.CFG_SCALE)),
                 os.path.join(SAMPLES_DIR, f"{tag}_text.png"))


def run_eval(tag):
    global best_val
    with use_ema():
        m = evaluate()
        sample(tag)
        s = score_of(m)
        new = s < best_val and step > 0
        if new:
            best_val = s
            lm.save_weights(best_path)
    write_metric(m=m)
    log(f"   eval @ {step}: {show(m)}" + ("  (new best, saved)" if new else ""))


# ----------------------------------------------------------------------------- train
log(f"{total_steps} steps | text samples: {TEXT_PROMPTS if DRAW else '-'}")
if MIX.get("i2t", 0) > 0:
    save_row(vq.decode_codes(V_CODES[SHOW_VAL]), os.path.join(SAMPLES_DIR, "describe_images.png"))
if not resumed:
    log("Eval of the starting model:")
    run_eval("step_000000")
lm.model.train()
t0, run, start = time.time(), {}, step

while step < total_steps:
    task = rng.choices(TASKS, WEIGHTS)[0]
    for gr in opt.param_groups:
        gr["lr"] = lr_at(step)
    loss = STEP_FN[task]()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    ema_update(step)
    step += 1
    run.setdefault(task, []).append(loss.item())

    if step % Config.LOG_EVERY == 0:
        el = time.time() - t0
        eta = el / (step - start) * (total_steps - step)
        parts = []
        for k, v in run.items():
            parts.append(f"{k} {sum(v) / len(v):.3f}")
            write_metric(task=k, train_loss=f"{sum(v) / len(v):.4f}")
        log(f"step {step}/{total_steps} | {' | '.join(parts)} | lr {lr_at(step):.1e} | "
            f"{el / 60:.0f}m elapsed, ETA {eta / 60:.0f}m")
        run = {}
    if step % Config.EVAL_EVERY == 0 or step == total_steps:
        run_eval(f"step_{step:06d}")
    if step % Config.SAVE_EVERY == 0:
        save_ckpt()

save_ckpt()
log(f"Training done (best score {best_val:.3f})")

# ----------------------------------------------------------------------------- final outputs
if os.path.exists(best_path):
    lm.load_weights(best_path)
if DRAW:
    shares = copy_check(lm.generate(prompts=[TEXT_PROMPTS[i % len(TEXT_PROMPTS)] for i in range(15)],
                                    cfg=Config.CFG_SCALE), data.train_codes)
    log("Copy check: closest training sequence shares " + ", ".join(f"{s:.0%}" for s in shares) +
        " of tokens (under ~20% = generating, over 50% = copying)")
    for p in TEXT_PROMPTS:
        save_row(vq.decode_codes(lm.generate(prompts=[p] * 8, cfg=Config.CFG_SCALE)),
                 os.path.join(SAMPLES_DIR, "final_" + "".join(c if c.isalnum() else "_" for c in p)[:60] + ".png"))
    reveal_video(vq.decode_codes(lm.generate(prompts=TEXT_PROMPTS[:4], cfg=Config.CFG_SCALE)),
                 os.path.join(OUT_DIR, "drawing.mp4"), grid=data.grid)
log("All done. Outputs in", OUT_DIR)
