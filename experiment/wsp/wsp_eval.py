"""
Fast, image-free score for the weight-space programming experiment.

Question: does a prompt in another language (default Spanish, "una foto de un tigre";
--lang fa for Persian) steer the model as well as the English training prompt
("a photo of a tiger")?  Measured as teacher-forced loss of
real held-out images (val split, never trained on) under each prompt. Lower = the
prompt explains the image better. "a photo" (unconditional) is the floor to beat.

    python3 wsp_eval.py --baseline           # once per language: score the untouched model
    python3 wsp_eval.py --patch wsp_patch.py # score a patch (apply(lm) edits weights)
    python3 wsp_eval.py --patch wsp_patch.py --save   # also write patched weights
    python3 wsp_eval.py --patch wsp_patch.py --final  # human only: also the hidden test classes

The patch file must define  apply(lm)  that edits lm.model in place without gradients.
"""

import argparse
import importlib.util
import json
import os
import random
import time

import torch
import torch.nn.functional as F

from image_lm import ImageLM

# Target-language names for a set of ImageNet animal classes (key = training label).
# Spanish: animals whose Spanish name is identical to the English one are left out.
ES = {
    "goldfish": "un pez dorado", "great white shark": "un tiburón blanco", "ostrich": "un avestruz",
    "bald eagle": "un águila calva", "flamingo": "un flamenco", "pelican": "un pelícano",
    "king penguin": "un pingüino rey", "tabby": "un gato atigrado", "lion": "un león",
    "tiger": "un tigre", "red fox": "un zorro rojo", "timber wolf": "un lobo gris",
    "white wolf": "un lobo blanco", "giant panda": "un panda gigante",
    "African elephant": "un elefante africano", "zebra": "una cebra", "brown bear": "un oso pardo",
    "ice bear": "un oso polar", "wood rabbit": "un conejo", "monarch": "una mariposa monarca",
    "bee": "una abeja", "ladybug": "una mariquita", "loggerhead": "una tortuga boba",
    "African chameleon": "un camaleón", "African crocodile": "un cocodrilo",
    "black swan": "un cisne negro", "goose": "un ganso", "macaw": "un guacamayo",
    "Siberian husky": "un husky siberiano", "Egyptian cat": "un gato egipcio", "cougar": "un puma",
    "leopard": "un leopardo", "cheetah": "un guepardo", "ox": "un buey", "ram": "un carnero",
    "orangutan": "un orangután", "gorilla": "un gorila", "chimpanzee": "un chimpancé",
    "lesser panda": "un panda rojo", "puffer": "un pez globo", "jellyfish": "una medusa",
    "snail": "un caracol", "killer whale": "una orca", "sea lion": "un león marino",
    "fox squirrel": "una ardilla", "beaver": "un castor", "porcupine": "un puercoespín",
    "tarantula": "una tarántula", "scorpion": "un escorpión",
}
FA = {
    "goldfish": "ماهی قرمز", "great white shark": "کوسه سفید بزرگ", "ostrich": "شترمرغ",
    "bald eagle": "عقاب سرسفید", "flamingo": "فلامینگو", "pelican": "پلیکان",
    "king penguin": "پنگوئن شاه", "golden retriever": "سگ گلدن رتریور", "tabby": "گربه راه‌راه",
    "lion": "شیر", "tiger": "ببر", "red fox": "روباه قرمز", "timber wolf": "گرگ خاکستری",
    "white wolf": "گرگ سفید", "giant panda": "پاندای غول‌پیکر", "African elephant": "فیل آفریقایی",
    "zebra": "گورخر", "brown bear": "خرس قهوه‌ای", "ice bear": "خرس قطبی",
    "wood rabbit": "خرگوش وحشی", "monarch": "پروانه مونارک", "bee": "زنبور عسل",
    "ladybug": "کفشدوزک", "loggerhead": "لاک‌پشت دریایی", "African chameleon": "آفتاب‌پرست",
    "African crocodile": "تمساح", "black swan": "قوی سیاه", "goose": "غاز",
    "macaw": "طوطی ماکائو", "Chihuahua": "سگ چیواوا", "Siberian husky": "سگ هاسکی",
    "Egyptian cat": "گربه مصری", "cougar": "شیر کوهی", "leopard": "پلنگ", "jaguar": "جگوار",
    "cheetah": "یوزپلنگ", "ox": "گاو نر", "ram": "قوچ", "orangutan": "اورانگوتان",
    "gorilla": "گوریل", "chimpanzee": "شامپانزه", "lesser panda": "پاندای سرخ",
    "puffer": "ماهی بادکنکی", "jellyfish": "عروس دریایی", "snail": "حلزون",
    "killer whale": "نهنگ قاتل", "sea lion": "شیر دریایی", "fox squirrel": "سنجاب",
    "beaver": "سگ آبی", "porcupine": "جوجه‌تیغی", "tarantula": "رتیل", "scorpion": "عقرب",
}
# Hidden Spanish test classes: animals that appear nowhere else in this project.
# Encoded only so they are not read by accident. The editing agent must never decode them.
ES_TEST_B64 = (
    "eyJoaXBwb3BvdGFtdXMiOiAidW4gaGlwb3DDs3RhbW8iLCAiaG9nIjogInVuIGNlcmRvIiwgInRocmVlLXRvZWQg"
    "c2xvdGgiOiAidW4gcGVyZXpvc28iLCAib3R0ZXIiOiAidW5hIG51dHJpYSIsICJza3VuayI6ICJ1bmEgbW9mZXRh"
    "IiwgImJhZGdlciI6ICJ1biB0ZWrDs24iLCAiQXJhYmlhbiBjYW1lbCI6ICJ1biBkcm9tZWRhcmlvIiwgImJpc29u"
    "IjogInVuIGJpc29udGUiLCAiaGFyZSI6ICJ1bmEgbGllYnJlIiwgIm1pbmsiOiAidW4gdmlzw7NuIiwgIndlYXNl"
    "bCI6ICJ1bmEgY29tYWRyZWphIiwgImJhYm9vbiI6ICJ1biBiYWJ1aW5vIiwgIm1lZXJrYXQiOiAidW5hIHN1cmlj"
    "YXRhIiwgIm1vbmdvb3NlIjogInVuYSBtYW5nb3N0YSIsICJoeWVuYSI6ICJ1bmEgaGllbmEiLCAibHlueCI6ICJ1"
    "biBsaW5jZSIsICJzbm93IGxlb3BhcmQiOiAidW4gbGVvcGFyZG8gZGUgbGFzIG5pZXZlcyIsICJodW1taW5nYmly"
    "ZCI6ICJ1biBjb2xpYnLDrSIsICJ0b3VjYW4iOiAidW4gdHVjw6FuIiwgInBlYWNvY2siOiAidW4gcGF2byByZWFs"
    "IiwgInZ1bHR1cmUiOiAidW4gYnVpdHJlIiwgImhlbiI6ICJ1bmEgZ2FsbGluYSIsICJjb2NrIjogInVuIGdhbGxv"
    "IiwgImJ1bGxmcm9nIjogInVuYSByYW5hIHRvcm8iLCAiYXhvbG90bCI6ICJ1biBham9sb3RlIiwgInN0YXJmaXNo"
    "IjogInVuYSBlc3RyZWxsYSBkZSBtYXIiLCAic2VhIHVyY2hpbiI6ICJ1biBlcml6byBkZSBtYXIiLCAia2luZyBj"
    "cmFiIjogInVuIGNhbmdyZWpvIHJlYWwiLCAiQW1lcmljYW4gbG9ic3RlciI6ICJ1bmEgbGFuZ29zdGEiLCAiZHJh"
    "Z29uZmx5IjogInVuYSBsaWLDqWx1bGEiLCAiYW50IjogInVuYSBob3JtaWdhIiwgImdyYXNzaG9wcGVyIjogInVu"
    "IHNhbHRhbW9udGVzIiwgImNvY2tyb2FjaCI6ICJ1bmEgY3VjYXJhY2hhIiwgInRpY2siOiAidW5hIGdhcnJhcGF0"
    "YSIsICJoZXJtaXQgY3JhYiI6ICJ1biBjYW5ncmVqbyBlcm1pdGHDsW8iLCAiZHVnb25nIjogInVuIGR1Z29uZ28i"
    "LCAiZWNoaWRuYSI6ICJ1biBlcXVpZG5hIiwgInBsYXR5cHVzIjogInVuIG9ybml0b3JyaW5jbyIsICJ3YXRlciBi"
    "dWZmYWxvIjogInVuIGLDumZhbG8gZGUgYWd1YSIsICJpYmV4IjogInVuYSBjYWJyYSBtb250w6lzIiwgImdhemVs"
    "bGUiOiAidW5hIGdhY2VsYSIsICJtYXJtb3QiOiAidW5hIG1hcm1vdGEiLCAiZ3VpbmVhIHBpZyI6ICJ1biBjb25l"
    "amlsbG8gZGUgaW5kaWFzIn0="
)

# language -> (template, visible dev names, hidden test names or None = split dev in half)
LANGS = {"es": ("una foto de {}", ES, "ES_TEST_B64"), "fa": ("عکس یک {}", FA, None)}
UNCOND = "a photo"

p = argparse.ArgumentParser()
p.add_argument("--lang", default="es", choices=sorted(LANGS))
p.add_argument("--run", default="runs/imnet_animals_2d")
p.add_argument("--weights", default="best_model_bf16.pt")
p.add_argument("--data", default="datasets/imagenet_animals.pt")
p.add_argument("--patch", default=None)
p.add_argument("--baseline", action="store_true")
p.add_argument("--save", action="store_true", help="write patched weights to the run folder")
p.add_argument("--final", action="store_true", help="also show the hidden test classes (run by the human only)")
p.add_argument("--per-class", type=int, default=4, help="val images per class")
p.add_argument("--batch", type=int, default=16)
args = p.parse_args()
TEMPLATE, NAMES, _test_key = LANGS[args.lang]
if _test_key:
    import base64
    NAMES = {**NAMES, **json.loads(base64.b64decode(globals()[_test_key]).decode())}

t0 = time.time()
torch.manual_seed(0)
lm = ImageLM.load(args.run, weights=args.weights)
dev = lm.device
cfg = json.load(open(os.path.join(args.run, "run_config.json")))
label_names = cfg["label_names"]
val_images, seed = cfg["config"].get("VAL_IMAGES", 2000), cfg["config"].get("SEED", 0)

# ---------------------------------------------------------------------------
# Data: the run's own val split (same rule as data.py), first view only
# ---------------------------------------------------------------------------
d = torch.load(args.data, mmap=True)
groups = d["groups"]
uniq = groups.unique()
g = torch.Generator().manual_seed(seed)
val_groups = set(uniq[torch.randperm(len(uniq), generator=g)[:val_images]].tolist())
V = d.get("views_per_image", 2)
first = torch.arange(0, len(groups), V)
img_labels = d["labels"][first]
codes_v0 = d["codes"][first]
by_class = {}
for gi in sorted(val_groups):
    by_class.setdefault(int(img_labels[gi]), []).append(gi)

# Classes with a target-language name, split once into dev (the editor may use) and test (it may not)
named = [n for n in NAMES if n in label_names]
missing = [n for n in NAMES if n not in label_names]
if missing:
    print("names not in this dataset (skipped):", missing)
rng = random.Random(0)
if _test_key:
    dev_set = set(LANGS[args.lang][1])
    SPLITS = {"dev": sorted(n for n in named if n in dev_set),
              "test": sorted(n for n in named if n not in dev_set)}
else:
    rng.shuffle(named)
    half = len(named) // 2
    SPLITS = {"dev": sorted(named[:half]), "test": sorted(named[half:])}
# Other classes (English prompts only): checks the edit does not damage the model
named_idx = {label_names.index(n) for n in named}
other = sorted(c for c in by_class if c not in named_idx)
rng.shuffle(other)
SPLITS["other"] = [label_names[c] for c in sorted(other[:48])]


def items(names):
    out = []
    for n in names:
        for gi in by_class.get(label_names.index(n), [])[:args.per_class]:
            out.append((n, gi))
    return out


@torch.no_grad()
def mean_loss(texts, gis):
    """Mean per-token loss of the images gis, each under its prompt text."""
    total, count = 0.0, 0
    for i in range(0, len(gis), args.batch):
        t, gb = texts[i:i + args.batch], gis[i:i + args.batch]
        codes = codes_v0[gb].long().to(dev)
        pids, pmask = lm.encode_texts(t)
        ids, mask, pos = lm.build_inputs(None, codes, prompt_ids=pids, prompt_mask=pmask)
        with lm.autocast():
            h = lm.model.model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1],
                               position_ids=pos[..., :-1]).last_hidden_state
            logits = lm.image_logits(h[:, pids.shape[1]:])
        total += F.cross_entropy(logits.float().reshape(-1, lm.codebook), codes.reshape(-1),
                                 reduction="sum").item()
        count += codes.numel()
    return total / count


def score(splits=("dev",)):
    r = {}
    for split in splits:
        it = items(SPLITS[split])
        gis = [gi for _, gi in it]
        en = mean_loss([lm.prompts[label_names.index(n)] for n, _ in it], gis)
        tg = mean_loss([TEMPLATE.format(NAMES[n]) for n, _ in it], gis)
        un = mean_loss([UNCOND] * len(gis), gis)
        r[split] = {"en": en, args.lang: tg, "uncond": un, "n_images": len(gis)}
    it = items(SPLITS["other"])
    r["other_en"] = mean_loss([lm.prompts[label_names.index(n)] for n, _ in it], [gi for _, gi in it])
    return r


base_path = os.path.join(args.run, f"wsp_baseline_{args.lang}.json")
if args.baseline or not os.path.exists(base_path):
    print("scoring the untouched model...")
    base = score(("dev", "test"))
    json.dump({"dev": SPLITS["dev"], "n_test_classes": len(SPLITS["test"]), "scores": base},
              open(base_path, "w"), indent=1, ensure_ascii=False)
else:
    base = json.load(open(base_path))["scores"]

if args.patch:
    spec = importlib.util.spec_from_file_location("wsp_patch", args.patch)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with torch.no_grad():
        mod.apply(lm)
    # Only weights count: copy the edited parameters into a fresh model, so hooks,
    # wrapped forwards, helper models or prompt rewriting inside the patch have no effect.
    edited = lm.model.state_dict()
    fresh = ImageLM.load(args.run, weights=args.weights)
    changed = 0
    with torch.no_grad():
        for k, v in fresh.model.state_dict().items():
            changed += (v != edited[k].to(v.device, v.dtype)).sum().item()
    fresh.model.load_state_dict(edited)
    del edited
    lm = fresh
    print(f"weights changed: {changed:,} (only these count)")
    res = score(("dev", "test") if args.final else ("dev",))
else:
    res = base


def steering(split, lang=args.lang):
    """How much class information the prompt gives, relative to the English prompt:
    100% = as good as English, 0% = no better than "a photo", negative = worse than no prompt.
    (Making Persian merely harmless, i.e. like "a photo", only reaches 0%.)"""
    r = res[split]
    return 100 * (r["uncond"] - r[lang]) / max(r["uncond"] - r["en"], 1e-9)


L = args.lang
print(f"\n{'':8}{'en':>9}{L:>9}{'uncond':>9}{L + ' steering':>13}{'(untouched)':>13}")
for split in (("dev", "test") if args.final else ("dev",)):
    r = res[split]
    b = base[split]
    base_steer = 100 * (b["uncond"] - b[L]) / max(b["uncond"] - b["en"], 1e-9)
    print(f"{split:8}{r['en']:9.4f}{r[L]:9.4f}{r['uncond']:9.4f}{steering(split):12.1f}%{base_steer:12.1f}%")
dmg = res["other_en"] - base["other_en"]
print(f"other classes, English: {res['other_en']:.4f} (change {dmg:+.4f}; must stay near 0)")
print(f"dev classes: {', '.join(SPLITS['dev'])}")
print(f"({time.time() - t0:.0f}s)")

if args.patch:
    out = {"patch": args.patch, "lang": args.lang, "scores": res, "steering_dev": steering("dev"),
           "other_en_change": dmg}
    if args.final:
        out["steering_test"] = steering("test")
    with open(os.path.join(args.run, "wsp_results.jsonl"), "a") as f:
        f.write(json.dumps(out) + "\n")
    if args.save:
        path = os.path.join(args.run, "wsp_patched_bf16.pt")
        lm.save_weights(path)
        print("saved", path)