"""
Settings shared by every script. Each value can be overridden with an
environment variable of the same name, e.g.  EPOCHS=8 RUN_NAME=test python train.py
"""

import os

# /workspace on Modal and RunPod, ./workspace anywhere else (e.g. your Mac)
WORKSPACE = os.environ.get(
    "WORKSPACE", "/workspace" if os.path.isdir("/workspace") else os.path.abspath("./workspace"))
if WORKSPACE.startswith("/workspace"):
    os.environ.setdefault("HF_HOME", f"{WORKSPACE}/hf_cache")   # keep downloads on the volume
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

RUNS_DIR = f"{WORKSPACE}/runs"


def env(name, default):
    v = os.environ.get(name)
    return default if v is None else type(default)(v)


class Config:
    RUN_NAME = env("RUN_NAME", "qwen05b_animals_v2")
    LLM_ID = env("LLM_ID", "Qwen/Qwen2.5-0.5B")
    DATA_PATH = env("DATA_PATH", f"{WORKSPACE}/datasets/animals_v2.pt")

    # Training
    EPOCHS = env("EPOCHS", 5)
    BATCH_SIZE = env("BATCH_SIZE", 64)          # 48GB+ cards; use 32 + GRAD_CHECKPOINTING=1 on 24GB
    GRAD_CHECKPOINTING = env("GRAD_CHECKPOINTING", 0)
    ROPE_2D = env("ROPE_2D", 1)                 # 1 = row/column-aware positions for image tokens
    COMPILE = env("COMPILE", 1)                 # torch.compile for training (set 0 if it errors)
    LR = env("LR", 2e-4)
    WARMUP_STEPS = env("WARMUP_STEPS", 300)
    WEIGHT_DECAY = env("WEIGHT_DECAY", 0.05)
    CFG_DROPOUT = env("CFG_DROPOUT", 0.1)
    VAL_IMAGES = env("VAL_IMAGES", 300)         # held-out source images (all of their views)

    # Monitoring
    LOG_EVERY = env("LOG_EVERY", 50)
    EVAL_EVERY = env("EVAL_EVERY", 500)         # val loss + samples + best-model check
    SAVE_EVERY = env("SAVE_EVERY", 500)

    # Sampling
    CFG_SCALE = env("CFG_SCALE", 4.0)
    # Labels shown in sample images (comma-separated names). Empty = first labels / evenly spaced.
    SHOWCASE = env("SHOWCASE", "tabby,golden retriever,tiger,lion,red fox,giant panda,flamingo,goldfish")
    SEED = env("SEED", 0)

    @classmethod
    def to_dict(cls):
        return {k: v for k, v in vars(cls).items() if k.isupper()}