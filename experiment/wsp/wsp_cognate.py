"""Dev-only cognate key: does a vowel-stripped key recover the English class?

General orthographic rule, not a list of translations. Gallery is English
class names. Only dev queries are scored.
"""
import ast
import json
import random

ACCENT = str.maketrans("áéíóúüñÁÉÍÓÚÜÑ", "aeiouunAEIOUUN")


def animal(phrase):
    for art in ("una ", "un "):
        if phrase.startswith(art):
            return phrase[len(art):]
    return phrase


def key(word):
    w = word.translate(ACCENT).lower()
    for a, b in (("qu", "k"), ("ll", "y"), ("ph", "f"), ("h", "")):
        w = w.replace(a, b)
    return "".join(c for c in w if c not in "aeiou" and c.isalpha())


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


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


def main():
    cfg = json.load(open("runs/imnet_animals_2d/run_config.json"))
    names = cfg["label_names"]
    es = load_es()
    dev = dev_names(names, es)
    # index English words and full names
    full = [(key(n), n) for n in names]
    words = []
    for n in names:
        for w in n.split():
            if len(w) >= 4:
                words.append((key(w), w, n))

    print(f"{'query':22} {'key':8} {'best full':22} {'d':>3} {'ok':5}")
    hit_full = 0
    for n in dev:
        q = animal(es[n])
        kq = key(q)
        scored = sorted(((lev(kq, kf), en) for kf, en in full), key=lambda t: (t[0], t[1]))
        d, best = scored[0]
        ok = best == n
        hit_full += ok
        print(f"{q:22} {kq:8} {best:22} {d:3d} {str(ok):5}")
    print(f"full-name key top1 {hit_full}/{len(dev)}")

    print("\nper Spanish word vs English words (len>=4)")
    # a class is recovered if one of its Spanish words uniquely matches one of its English words
    recovered = 0
    for n in dev:
        q = animal(es[n])
        en_words = {w.lower() for w in n.split() if len(w) >= 4}
        print(f"  {q}")
        got = False
        for sw in q.split():
            ks = key(sw)
            if len(ks) < 3:
                continue
            scored = sorted(((lev(ks, kw), ew, en) for kw, ew, en in words), key=lambda t: (t[0], t[1]))
            d, ew, en = scored[0]
            d2 = scored[1][0]
            mark = ""
            if d <= 1 and d2 > d and en == n:
                mark = "  <-- unique correct"
                got = True
            elif d == 0 and en == n:
                mark = "  <-- exact correct"
                got = True
            print(f"    {sw:16} {ks:6} -> {ew:16} d={d} (2nd {d2}) class={en}{mark}")
        recovered += got
    print(f"classes with a unique word hit {recovered}/{len(dev)}")


if __name__ == "__main__":
    main()
