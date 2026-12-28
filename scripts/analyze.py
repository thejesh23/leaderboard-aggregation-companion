"""Turn results/cells/*.npz into the summary tables, applying the readings fixed in ANALYSIS_PLAN.md.

usage: analyze.py [--root DIR]    writes results/{summary,per_family,ablations,transfer}.csv and results/tests.json
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

p = argparse.ArgumentParser(); p.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(p.parse_args().root, "results"); MARGIN = 1.0
TEST = ["geometric", "zscore", "borda", "copeland", "topsis", "edas", "vikor", "anchor_z", "anchor_pct"]
PAIRS = [("anchor_z", "zscore"), ("anchor_pct", "borda")]
RELATIVE = ["zscore", "borda", "copeland", "topsis", "edas", "vikor"]; CTRL = ["topsis_mm", "vikor_0", "vikor_1"]


def reading(lo, hi):
    if hi < -MARGIN: return "materially better"
    if lo > MARGIN: return "materially worse"
    if hi < 0: return "better, not shown material"
    if lo > 0: return "worse, not shown material"
    return "equivalent" if -MARGIN < lo and hi < MARGIN else "inconclusive"


def holm(ps):
    o, out, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); out[j] = run
    return out


def boot_p(x):
    n = len(x); return min(1.0, 2 * (1 + min((x <= 0).sum(), (x >= 0).sum())) / (n + 1))


def load(name):
    with np.load(f"{R}/cells/{name}.npz", allow_pickle=False) as z: return {k: z[k] for k in z.files}


summary, per, tests, abl, trans = [], [], {}, [], []
for s in ("v1", "mteb", "v2"):
    pt = load(f"{s}__point"); rules = [str(r) for r in pt["rules"]]; ix = {r: i for i, r in enumerate(rules)}; F = len(pt["fams"])
    pack = f"{R}/boot_{s}.npz"                                  # written by pack.py from the bootstrap cells
    if os.path.exists(pack):
        with np.load(pack) as z: B = {k: z[k] for k in z.files}
    else:
        Z = [load(os.path.basename(f)[:-4]) for f in sorted(glob.glob(f"{R}/cells/{s}__boot*.npz"))]
        B = {k: np.stack([z[k].mean(0) for z in Z]) for k in ("regret", "sregret", "rho", "reversal", "random")}
    n_boot = len(B["regret"])
    rng = np.random.default_rng(7); pick = rng.integers(0, F, (n_boot, F))
    two = lambda x: np.take_along_axis(x, pick.reshape(pick.shape + (1,) * (x.ndim - 2)), 1).mean(1)
    q = lambda x: np.percentile(x, [2.5, 97.5])
    est = pt["regret"].mean((0, 1)); m = ix["mean"]; bA, bB = B["regret"].mean(1), two(B["regret"])
    tests[s] = {"replicates": n_boot, "random_regret": float(pt["random"].mean()), "random_ci": q(B["random"].mean(1)).tolist()}
    raw = holm(np.array([boot_p(bA[:, ix[r]] - bA[:, m]) for r in TEST]))
    for r in rules:
        i = ix[r]; row = {"suite": s, "rule": r, "regret": est[i], "regret_lo": q(bA[:, i])[0], "regret_hi": q(bA[:, i])[1],
                          "sregret": pt["sregret"].mean((0, 1))[i], "rho": pt["rho"].mean((0, 1))[i], "tie": pt["tie"].mean((0, 1))[i]}
        if r != "mean":
            d, a, b = est[i] - est[m], q(bA[:, i] - bA[:, m]), q(bB[:, i] - bB[:, m])
            row.update(delta=d, A_lo=a[0], A_hi=a[1], B_lo=b[0], B_hi=b[1], boot_mean=(bA[:, i] - bA[:, m]).mean(), reading_A=reading(*a), reading_B=reading(*b))
            if r in TEST: row["p_holm"] = raw[TEST.index(r)]
        for k, n in enumerate(("rev_remove", "win_remove", "rev_copy", "win_copy")):
            row[n] = 100 * pt["reversal"].mean(0)[k, i]
            if r in RELATIVE + CTRL: row[n + "_lo"], row[n + "_hi"] = 100 * q(B["reversal"][:, k, i])
        summary.append(row)
        for h, f in enumerate(pt["fams"]):
            x = B["regret"][:, h, i] - B["regret"][:, h, m]; v = pt["regret"].mean(0)[h]
            per.append({"suite": s, "family": str(f), "rule": r, "regret": v[i], "delta": v[i] - v[m], "lo": q(x)[0], "hi": q(x)[1],
                        "random": pt["random"].mean(0)[h], "rho": pt["rho"].mean(0)[h, i]})
    side = lambda x: (1 + (x >= MARGIN).sum()) / (len(x) + 1)          # H2, one-sided against +1 point
    hp = holm(np.array([side(bA[:, ix[a]] - bA[:, ix[b]]) for a, b in PAIRS]))
    tests[s]["H2"] = {f"{a} - {b}": {"delta": float(est[ix[a]] - est[ix[b]]), "A": q(bA[:, ix[a]] - bA[:, ix[b]]).tolist(),
                                     "B": q(bB[:, ix[a]] - bB[:, ix[b]]).tolist(), "p_holm": float(hp[k])} for k, (a, b) in enumerate(PAIRS)}
    tests[s]["H3"] = {r: bool(q(B["reversal"][:, 0, ix[r]])[0] > .05) for r in RELATIVE}
    for h, f in enumerate(pt["fams"]):
        t = pt["transfer"].mean(0)[h]
        trans.append({"suite": s, "family": str(f), "retained_corr": t[0], "heldout_corr": t[1], "regret_mean_rule": pt["regret"].mean(0)[h, m],
                      "random": pt["random"].mean(0)[h], "gain_share": 1 - pt["regret"].mean(0)[h, m] / pt["random"].mean(0)[h],
                      "best_minus_mean": (pt["regret"].mean(0)[h, [ix[r] for r in TEST]]).min() - pt["regret"].mean(0)[h, m]})
    for f in sorted(glob.glob(f"{R}/cells/{s}__*.npz")):
        c = os.path.basename(f)[:-4].split("__")[1]
        if c.startswith("boot"): continue
        z = load(f"{s}__{c}"); e = z["regret"].mean((0, 1))
        for r in rules:
            abl.append({"suite": s, "cell": c, "rule": r, "regret": e[ix[r]], "delta": e[ix[r]] - e[m], "random": z["random"].mean(),
                        "rev_remove": 100 * z["reversal"].mean(0)[0, ix[r]], "rev_copy": 100 * z["reversal"].mean(0)[2, ix[r]],
                        "mc_se": float((z["regret"][:, :, ix[r]] - z["regret"][:, :, m]).mean(1).std(ddof=1) / len(z["regret"]) ** .5)})
for n, d in (("summary", summary), ("per_family", per), ("ablations", abl), ("transfer", trans)):
    pd.DataFrame(d).to_csv(f"{R}/{n}.csv", index=False, float_format="%.4f")
json.dump(tests, open(f"{R}/tests.json", "w"), indent=1)
d = pd.DataFrame(summary); pd.set_option("display.width", 220)
print(d[["suite", "rule", "regret", "delta", "A_lo", "A_hi", "B_lo", "B_hi", "p_holm", "rho", "tie", "rev_remove", "win_remove", "rev_copy", "win_copy"]].round(2).to_string(index=False))
print(d[["suite", "rule", "reading_A", "reading_B"]].dropna().to_string(index=False)); print(json.dumps(tests, indent=1))
