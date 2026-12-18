"""Dev-only check of the translation rule. Fills wsp_rank_cache.json.

Does not read or print the hidden test split.
"""
import ast
import json
import random

from image_lm import ImageLM
import wsp_patch


def dev_phrases():
    tree = ast.parse(open("wsp_eval.py").read())
    es = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ES" for t in node.targets):
            es = ast.literal_eval(node.value)
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    named = [n for n in es if n in cfg["label_names"]]
    rng = random.Random(0)
    rng.shuffle(named)
    dev = sorted(named[:len(named) // 2])
    phrases = []
    for n in dev:
        rest = es[n]
        for art in ("una ", "un "):
            if rest.startswith(art):
                rest = rest[len(art):]
                break
        phrases.append((n, rest))
    return phrases


def main():
    pairs = dev_phrases()
    print("spelling, before the model", flush=True)
    # string_match needs the name list; build it from prompts without loading weights
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    names = [p[len("a photo of a "):] for p in cfg["model"]["prompts"]]

    def string_match(phrase):
        scored = sorted((wsp_patch._norm_dist(phrase, name), name) for name in names)
        gap = scored[1][0] - scored[0][0]
        ok = scored[0][0] <= wsp_patch.STRING_MAX and gap >= wsp_patch.STRING_GAP
        return (scored[0][1] if ok else None), scored[0][0], gap

    for en, es in pairs:
        hit, dist, gap = string_match(es)
        print(f"  {es:22} {hit!r:22} dist {dist:.2f} gap {gap:.2f}", flush=True)

    print("\nloading models", flush=True)
    lm = ImageLM.load("runs/imnet_animals_2d")
    wsp_patch.apply(lm)
    tr = lm._wsp_translator
    print(f"static rows {wsp_patch.apply.n_rows}  weights {wsp_patch.apply.n_weights}", flush=True)
    yes = 0
    for en, es in pairs:
        got = tr.lookup(es)
        mark = "OK" if got == en else ("ABSTAIN" if got is None else "WRONG")
        yes += got is not None
        print(f"  {es:22} -> {got!r:22} want {en:22} {mark}", flush=True)
    print(f"accepted {yes}/{len(pairs)}", flush=True)


if __name__ == "__main__":
    main()
