"""Post hoc description, added after the results were seen (not part of ANALYSIS_PLAN.md). Writes results/posthoc.json.

1. How often each rule picks the same model as the mean, and the regret difference on the pools where it does not.
2. The share of weight each family gets from its spread: SD (mean), SD/RMS (TOPSIS), SD/mean (EDAS), equal (z-score).
3. How much of the variation in regret lies between held-out families and how much between rules (points and SD units).
4. Copeland parity: with an odd number of families and no ties, one removal cannot strictly flip a pair (random check).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from study import ROOT, RULES, load, draw, score
out = {}
for s, panel in (("v1", 50), ("mteb", 30), ("v2", 50)):
    D = load(s); w = np.ones(D["block"].max() + 1); F = len(D["fams"]); rng = np.random.default_rng(4004)
    same, gap = np.zeros((10, F, len(RULES))), [[] for _ in RULES]
    for p in range(10):
        A, P = draw(rng, D, w, 500, 20, panel)
        for h in range(F):
            k = [j for j in range(F) if j != h]; y = D["Y"][P, h]; sc = score(D["Y"][P][:, :, k], D["Y"][A][:, k])
            pick = lambda v: v == v.max(1, keepdims=True)
            m = pick(sc["mean"]); reg = lambda t: y.max(1) - (y * t).sum(1) / t.sum(1)
            for i, r in enumerate(RULES):
                t = pick(sc[r]); eq = (t == m).all(1); same[p, h, i] = eq.mean(); gap[i].append((reg(t) - reg(m))[~eq])
    Y = D["Y"]; sd, mu, rms = Y.std(0), Y.mean(0), np.sqrt((Y ** 2).mean(0)); sh = lambda v: dict(zip(D["fams"], np.round(v / v.sum(), 3).tolist()))
    def shares(key):
        with np.load(f"{ROOT}/results/cells/{s}__point.npz") as z: g = z[key].mean(0)[:, :10]
        e = g - g.mean(); a, b = e.mean(1, keepdims=True), e.mean(0, keepdims=True)
        ss = np.array([(a ** 2).sum() * g.shape[1], (b ** 2).sum() * g.shape[0], ((e - a - b) ** 2).sum()])
        return np.round(ss / ss.sum(), 3).tolist()
    out[s] = {"same_pick_as_mean": {r: round(float(same[:, :, i].mean()), 3) for i, r in enumerate(RULES)},
              "regret_gap_when_different": {r: round(float(np.concatenate(gap[i]).mean()), 2) if r != "mean" else None for i, r in enumerate(RULES)},
              "weight_share": {"mean": sh(sd), "topsis": sh(sd / rms), "edas": sh(sd / mu)},
              "variance_share_family_rule_interaction": {"points": shares("regret"), "sd_units": shares("sregret")}, "family_mean": dict(zip(D["fams"], mu.round(1).tolist()))}
rng, cop = np.random.default_rng(1), {}
for K in (3, 4, 5, 6, 7, 8):
    Z = rng.random((4000, 20, K)); a = score(Z, Z[0], ["copeland"])["copeland"][:, 1:]; b = score(Z[:, 1:], Z[0], ["copeland"])["copeland"]
    cop[str(K)] = round(100 * float(((a[:, :, None] > a[:, None]) & (b[:, :, None] < b[:, None])).any((1, 2)).mean()), 2)
out["copeland_reversal_percent_on_noise_by_K"] = cop
json.dump(out, open(f"{ROOT}/results/posthoc.json", "w"), indent=1); print(json.dumps(out, indent=1))
