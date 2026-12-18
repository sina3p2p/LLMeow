"""Small interpolations of early layers back toward the base model.

Full restores destroy image loss. A small step back might keep English within
the allowed drift and recover a little cross-lingual signal. Template token
embeddings are copied in every condition.
"""
import ast
import json
import random

import torch
from safetensors import safe_open

from image_lm import ImageLM
from wsp_probe import mean_loss, val_index

RUN = "runs/imnet_animals_2d"
BASE = ("/Users/sina/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/"
        "060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors")


def dev_es(label_names):
    tree = ast.parse(open("wsp_eval.py").read())
    es = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ES" for t in node.targets):
            es = ast.literal_eval(node.value)
    named = [n for n in es if n in label_names]
    rng = random.Random(0)
    rng.shuffle(named)
    dev = sorted(named[:len(named) // 2])
    return {n: es[n] for n in dev}


def main():
    cfg = json.load(open(f"{RUN}/run_config.json"))
    label_names = cfg["label_names"]
    es = dev_es(label_names)
    dev = list(es)
    print("loading...", flush=True)
    lm = ImageLM.load(RUN)
    lm.model.eval()
    tok = lm.tokenizer
    backup = {k: v.detach().clone() for k, v in lm.model.state_dict().items()}
    base_w = {}
    with safe_open(BASE, framework="pt") as f:
        for k in f.keys():
            if k.startswith("model.layers."):
                base_w[k] = f.get_tensor(k).float()

    en_ids = set()
    for p in lm.prompts:
        en_ids.update(tok.encode(p, add_special_tokens=False))
    pairs = (("una", "a"), ("Ġuna", "Ġa"), ("Ġun", "Ġa"), ("un", "a"),
             ("Ġfoto", "Ġphoto"), ("foto", "photo"), ("Ġde", "Ġof"), ("de", "of"))
    tmpl = []
    for a, b in pairs:
        ia, ib = tok.convert_tokens_to_ids(a), tok.convert_tokens_to_ids(b)
        if ia is not None and ia not in en_ids and ia < lm.code_start:
            tmpl.append((ia, ib))

    by_class, codes = val_index(label_names)
    items = []
    for n in dev:
        for gi in by_class.get(label_names.index(n), [])[:2]:
            items.append((n, gi))
    gis = [gi for _, gi in items]
    texts_en = [lm.prompts[label_names.index(n)] for n, _ in items]
    texts_es = [f"una foto de {es[n]}" for n, _ in items]
    texts_un = ["a photo"] * len(items)

    def layer_of(k):
        return int(k.split(".")[2])

    def setup(pred, alpha):
        with torch.no_grad():
            sd = lm.model.state_dict()
            for k, v in backup.items():
                sd[k].copy_(v)
            for k, w in base_w.items():
                if k not in sd or not pred(k) or tuple(sd[k].shape) != tuple(w.shape):
                    continue
                b = w.to(sd[k].device, dtype=sd[k].dtype)
                sd[k].copy_((1 - alpha) * sd[k] + alpha * b)
            E = lm.model.get_input_embeddings().weight
            src = backup["model.embed_tokens.weight"]
            for ia, ib in tmpl:
                E[ia].copy_(src[ib])

    def report(tag):
        en = mean_loss(lm, texts_en, gis, codes)
        esl = mean_loss(lm, texts_es, gis, codes)
        un = mean_loss(lm, texts_un, gis, codes)
        steer = 100 * (un - esl) / max(un - en, 1e-9)
        print(f"{tag:32} en {en:.4f} ({en - 7.9310:+.4f}) es {esl:.4f} un {un:.4f} steer {steer:7.1f}%",
              flush=True)

    configs = [
        ("early0-11 a=0.05", lambda k: layer_of(k) <= 11, 0.05),
        ("early0-11 a=0.10", lambda k: layer_of(k) <= 11, 0.10),
        ("early0-11 a=0.20", lambda k: layer_of(k) <= 11, 0.20),
        ("attn-all a=0.10", lambda k: ".self_attn." in k, 0.10),
        ("attn-all a=0.25", lambda k: ".self_attn." in k, 0.25),
        ("mlp0-8 a=0.10", lambda k: ".mlp." in k and layer_of(k) <= 8, 0.10),
        ("mlp0-8 a=0.25", lambda k: ".mlp." in k and layer_of(k) <= 8, 0.25),
    ]
    for name, pred, alpha in configs:
        setup(pred, alpha)
        report(name)


if __name__ == "__main__":
    main()
