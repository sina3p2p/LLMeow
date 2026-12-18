"""
Varied training prompts, so the model learns to read language instead of memorizing
one fixed sentence per class.

For every training image one prompt is drawn:
    p_uncond                 empty prompt (unconditional, for classifier-free guidance)
    p_caption                its own caption (full, first sentence, with or without "The image shows")
    p_spanish                Spanish name (only for the ES_TRAIN classes)
    otherwise                an English template with the class name (sometimes an ImageNet synonym)

No wording is special: "white fox", "a white fox", "a photo of a white fox" and a full
caption are all ordinary prompts, and the model draws an image for any of them.
"""

import random
import re

from eval_names import ES_TRAIN

# English templates, all equally likely. {a} = "a" / "an", {n} = name. Bare names come
# up often, so the model does not depend on "a photo of".
EN_TEMPLATES = [
    "{n}", "{a} {n}", "the {n}", "{a} {n} in the wild", "{a} {n}, outdoors",
    "a photo of {a} {n}", "a picture of {a} {n}", "an image of {a} {n}",
    "a close-up of {a} {n}", "a cute {n}", "{a} {n} looking at the camera",
]
# Never used in training: scored during eval to test unseen wording
EN_HELDOUT = "a photograph showing {a} {n}"

ES_TEMPLATES = ["una foto de {n}", "{n}", "una imagen de {n}", "{n} en la naturaleza",
                "una fotografía de {n}"]
ES_EVAL = "una foto de {n}"

CAPTION_LEADS = re.compile(r"^(the image shows|the image is of|this image shows|in this image,?|"
                           r"the picture shows|the photo shows)\s+", re.I)


def article(name):
    return "an" if name[:1].lower() in "aeiou" else "a"


def en_prompt(template, name):
    return template.format(a=article(name), n=name)


def first_sentence(text):
    m = re.search(r"[.!?](\s|$)", text)
    return text[:m.end()].strip() if m else text


def strip_lead(text):
    t = CAPTION_LEADS.sub("", text)
    return t[:1].lower() + t[1:] if t != text else text


class PromptMixer:
    def __init__(self, label_names, uncond_prompt, captions=None, synonyms=None,
                 p_uncond=0.1, p_caption=0.45, p_spanish=0.0, p_synonym=0.1, seed=0):
        """captions: list indexed by source-image id (str or None), or None.
        synonyms: {label: [names]} or None."""
        self.names = label_names
        self.uncond = uncond_prompt
        self.captions = captions
        self.synonyms = synonyms or {}
        self.p_uncond, self.p_caption = p_uncond, p_caption
        self.p_spanish, self.p_synonym = p_spanish, p_synonym
        self.es = {label_names.index(n): v for n, v in ES_TRAIN.items() if n in label_names}
        self.rng = random.Random(seed)

    def caption_variant(self, cap):
        r = self.rng
        text = cap if r.random() < 0.5 else first_sentence(cap)
        return strip_lead(text) if r.random() < 0.5 else text

    def class_prompt(self, label):
        r = self.rng
        name = self.names[label]
        syn = self.synonyms.get(label)
        if syn and len(syn) > 1 and r.random() < self.p_synonym:
            name = r.choice(syn[1:])
        return en_prompt(r.choice(EN_TEMPLATES), name)

    def one(self, label, group):
        r = self.rng
        if r.random() < self.p_uncond:
            return self.uncond
        cap = self.captions[group] if self.captions is not None else None
        if cap and r.random() < self.p_caption / (1 - self.p_uncond):
            return self.caption_variant(cap)
        if label in self.es and r.random() < self.p_spanish:
            return r.choice(ES_TEMPLATES).format(n=self.es[label])
        return self.class_prompt(label)

    def sample(self, labels, groups):
        return [self.one(int(y), int(g)) for y, g in zip(labels, groups)]


def fit_to_length(texts, tokenizer, length):
    """Prompts longer than `length` tokens: use the first sentence (else they are cut)."""
    out = []
    for t in texts:
        if len(t) > 3 * length and len(tokenizer.encode(t, add_special_tokens=False)) > length:
            t = first_sentence(t)
        out.append(t)
    return out


# ----------------------------------------------------------------------------- image -> text
QUESTIONS = ["Describe this image.\n", "What is in this picture?\n", "Caption:", "What do you see?\n",
             "Write a short caption for this photo.\n", "What animal is this?\n"]


class AnswerMixer:
    """Question + answer about an image: its caption, the class name, or both."""

    def __init__(self, label_names, captions=None, seed=0):
        self.names, self.captions = label_names, captions
        self.rng = random.Random(seed + 1)

    def one(self, label, group):
        r = self.rng
        name = self.names[label]
        cap = self.captions[group] if self.captions is not None else None
        q = r.choice(QUESTIONS)
        if q.startswith("What animal") or not cap:
            return q, f"This is a photo of {article(name)} {name}."
        x = r.random()
        if x < 0.6:
            return q, cap if r.random() < 0.5 else first_sentence(cap)
        if x < 0.8:
            return q, f"A photo of {article(name)} {name}."
        return q, f"{name[:1].upper() + name[1:]}. {first_sentence(cap)}"

    def sample(self, labels, groups):
        qa = [self.one(int(y), int(g)) for y, g in zip(labels, groups)]
        return [q for q, _ in qa], [a for _, a in qa]