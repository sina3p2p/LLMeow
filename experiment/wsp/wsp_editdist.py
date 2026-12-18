"""Dev-only: is the Spanish animal string nearest its English class by edit distance?

Gallery is every English class name. Queries are the dev Spanish animal phrases
with the article removed. No test names are printed or used.
"""
import ast
import json
import random


def load_es():
    tree = ast.parse(open("wsp_eval.py").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("ES not found")


def dev_names(label_names, es):
    named = [n for n in es if n in label_names]
    rng = random.Random(0)
    rng.shuffle(named)
    return sorted(named[:len(named) // 2])


def animal(phrase):
    for art in ("una ", "un "):
        if phrase.startswith(art):
            return phrase[len(art):]
    return phrase


def lev(a, b):
    a, b = a.lower(), b.lower()
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def norm(a, b):
    return lev(a, b) / max(len(a), len(b), 1)


def main():
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    names = cfg["label_names"]
    es = load_es()
    dev = dev_names(names, es)
    # also compare against the content words of multi-word English names
    print(f"{'spanish':22} {'nearest en':22} {'d':>5} {'correct?':8} second")
    hit = 0
    for n in dev:
        q = animal(es[n])
        scored = sorted(((norm(q, en), en) for en in names), key=lambda t: t[0])
        best_d, best = scored[0]
        second_d, second = scored[1]
        ok = best == n
        hit += ok
        # also: best among content-word match (any English word contained)
        print(f"{q:22} {best:22} {best_d:5.2f} {str(ok):8} {second} ({second_d:.2f})")
    print(f"top1 {hit}/{len(dev)}")


if __name__ == "__main__":
    main()
