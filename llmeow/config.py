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
    UNCOND_PROMPT = env("UNCOND_PROMPT", "")    # "no prompt" for classifier-free guidance: empty,
                                                # so no wording (like "a photo") is special
    VAL_IMAGES = env("VAL_IMAGES", 300)         # held-out source images (all of their views)

    # Prompts (see prompts.py). Captions: <dataset>_captions.pt from caption_imagenet.py
    CAPTIONS_PATH = env("CAPTIONS_PATH", "")    # "" = next to DATA_PATH if it exists, "none" = off
    PROMPT_LEN = env("PROMPT_LEN", 48)          # prompt tokens (fixed, longer ones are cut)
    P_CAPTION = env("P_CAPTION", 0.45)          # share of samples with their image caption
    P_SYNONYM = env("P_SYNONYM", 0.1)           # class-name prompts that use an ImageNet synonym
    P_SPANISH = env("P_SPANISH", 0.0)           # >0: also train on Spanish names (ES_TRAIN classes); off by default
                                                # so other languages are only measured, never taught
    # Tasks, picked per step: t2i = draw (text -> image), i2t = describe (image -> text),
    # text = plain text replay (keeps the language). Stage 1: "i2t:0.8,text:0.2";
    # stage 2: "t2i:0.6,i2t:0.2,text:0.2"
    TASK_MIX = env("TASK_MIX", "t2i:0.6,i2t:0.2,text:0.2")
    MAX_STEPS = env("MAX_STEPS", 0)             # >0: stop here instead of after EPOCHS
    I2T_LEN = env("I2T_LEN", 80)                # question + answer tokens (fixed)
    TEXT_PATH = env("TEXT_PATH", f"{WORKSPACE}/datasets/text_replay.pt")  # from prepare_text.py
    TEXT_BATCH = env("TEXT_BATCH", 16)          # sequences of plain text per text step
    TEXT_EN_SHARE = env("TEXT_EN_SHARE", 0.5)   # share of English in the text replay; the rest is
                                                # spread evenly over the other languages
    INIT_FROM = env("INIT_FROM", "")            # weights to start from, e.g. /workspace/runs/x/best_model_bf16.pt
    EMA_DECAY = env("EMA_DECAY", 0.9995)        # 0 = off. Eval, samples and saved weights use the EMA

    # Monitoring
    LOG_EVERY = env("LOG_EVERY", 50)
    EVAL_EVERY = env("EVAL_EVERY", 500)         # val loss + samples + best-model check
    SAVE_EVERY = env("SAVE_EVERY", 500)

    # Sampling
    CFG_SCALE = env("CFG_SCALE", 4.0)
    # Labels shown in sample images (comma-separated names). Empty = first labels / evenly spaced.
    SHOWCASE = env("SHOWCASE", "tabby,golden retriever,tiger,lion,red fox,giant panda,flamingo,goldfish")
    # Free-text sample prompts ("|"-separated); the Spanish and Persian ones are never trained on
    SAMPLE_PROMPTS = env("SAMPLE_PROMPTS", "a red fox sleeping in the snow|two kittens playing on a sofa|"
                         "a golden retriever puppy running on the beach|a tiger walking through tall grass|"
                         "a flamingo standing in shallow water|a giant panda eating bamboo|"
                         "una foto de un tigre|عکس یک روباه قرمز در برف")
    SEED = env("SEED", 0)

    @classmethod
    def to_dict(cls):
        return {k: v for k, v in vars(cls).items() if k.isupper()}