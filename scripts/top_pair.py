"""Which pairs reverse inside the TOPSIS top ten of the whole v2 table? Same 200 removals as leading.py. usage: top_pair.py (about 1 min)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import Counter
import numpy as np
from study import load, score
Y = load("v2")["Y"]; n = len(Y); f = score(Y[None], Y[:2], ["topsis"])["topsis"][0]; top = np.argsort(-f, kind="stable")[:10]
rng = np.random.default_rng([4004, 8]); rng.choice(len(load("v1")["Y"]), 200, replace=False); pairs, hit = Counter(), 0
for q in rng.choice(n, 200, replace=False):
    keep = np.arange(n) != q; g = np.full(n, np.nan); g[keep] = score(Y[keep][None], Y[:2], ["topsis"])["topsis"][0]; found = set()
    for a in top[top != q]: found |= {tuple(sorted((int(a), int(b)))) for b in np.where(keep & ((f[a] - f) * (g[a] - g) < 0))[0]}
    hit += bool(found); pairs.update(found)
(a, b), c = pairs.most_common(1)[0]
print(f"top ten reordered in {hit} of 200 removals; one pair (scores {f[a]:.6f} and {f[b]:.6f}) reversed in {c} of them")
