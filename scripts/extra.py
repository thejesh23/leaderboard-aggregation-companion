"""Paired contrasts added after review round 1 (not in ANALYSIS_PLAN.md; see DEPARTURES.md). No model inference.

usage: extra.py [--workers N] [--reps B]    writes results/extra_boot_<suite>.npz and results/extra.json
Every variant sees the same pools and panels, and regret is always in raw points on the hidden family:
  family      the primary design (raw family scores)
  subtask     rules applied to subtasks, with every subtask of the hidden family removed
  normalized  rules applied to chance-normalized family scores (v1, v2)
Also: reversals per retained pair, reversals between rank neighbours, drawn majority contests, reversals on the K-1 families used for selection, and
a point estimate for pools of large models.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from study import ROOT, RULES, RELATIVE, load, draw, score, flips, ranks
PANEL = {"v1": 50, "mteb": 30, "v2": 50}; VAR = {"v1": ("family", "subtask", "normalized"), "mteb": ("family", "subtask"), "v2": ("family", "subtask", "normalized")}
_c = {}


def data(s):
    if s in _c: return _c[s]
    D = load(s); T = load(s, level="subtask"); assert (D["Y"] == T["Y"]).all(); X = {"family": (D["Y"], np.arange(len(D["fams"]))), "subtask": (T["X"], T["owner"])}
    if s != "mteb":
        f = pd.read_csv(f"{ROOT}/data/{s}_families.csv.gz", index_col=0); m = pd.read_csv(f"{ROOT}/data/{s}_models.csv.gz", index_col=0, keep_default_na=False)
        keep = (f > 0).all(axis=1).to_numpy() & (m.listed.astype(str) == "True").to_numpy()
        if s == "v2": keep &= (m.flagged.astype(str) != "True").to_numpy()
        N = pd.read_csv(f"{ROOT}/data/{s}_normalized.csv.gz", index_col=0).loc[f.index][f.columns].to_numpy(float)[keep]
        assert np.array_equal(f.to_numpy(float)[keep], D["Y"]) and np.isfinite(N).all(); X["normalized"] = (N, np.arange(N.shape[1]))
    _c[s] = (D, X); return _c[s]


def regret(D, X, A, P, h):
    x, owner = X; k = owner != h; y = D["Y"][P, h]; out = np.empty(len(RULES))
    for i, s in enumerate(score(x[P][:, :, k], x[A][:, k]).values()):
        t = s == s.max(1, keepdims=True); out[i] = (y.max(1) - (y * t).sum(1) / t.sum(1)).mean()
    return out


def rep(a):
    s, b, panels, n = a; D, X = data(s); rng = np.random.default_rng([4004, list(PANEL).index(s), b]); nb, F = D["block"].max() + 1, len(D["fams"])
    w = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float) if b else np.ones(nb); o = np.zeros((len(VAR[s]), F, len(RULES)))
    with np.errstate(all="ignore"):
        for _ in range(panels):
            A, P = draw(rng, D, w, n, 20, PANEL[s])
            for v, name in enumerate(VAR[s]): o[v] += np.stack([regret(D, X[name], A, P, h) for h in range(F)]) / panels
    return o


def pairs(s):
    D, _ = data(s); rng = np.random.default_rng([4004, 99]); Y = D["Y"]; F = Y.shape[1]; rel = [r for r in RULES if r in RELATIVE]; acc = {r: np.zeros(4) for r in rel}; m = 20; drawn = 0.0
    for _ in range(20):
        A, P = draw(rng, D, np.ones(D["block"].max() + 1), 500, m, PANEL[s]); Z = Y[P]; gone = rng.integers(0, m, 500); K = np.array([np.delete(np.arange(m), j) for j in range(m)])[gone]
        w = (Z[:, :, None] > Z[:, None]).sum(3); drawn += ((w == w.transpose(0, 2, 1)).sum() - 500 * m) / (500 * m * (m - 1)) / 20
        for sel in [None] + list(range(F)):
            c = [j for j in range(F) if j != sel]; full, less = score(Z[:, :, c], Y[A][:, c], RELATIVE), score(np.take_along_axis(Z, K[:, :, None], 1)[:, :, c], Y[A][:, c], RELATIVE)
            for r in rel:
                a, b = np.take_along_axis(full[r], K, 1), less[r]
                if sel is not None: acc[r][3] += flips(a, b).mean() / F; continue
                f = (a[:, :, None] > a[:, None]) & (b[:, :, None] < b[:, None]); near = np.abs(ranks(a)[:, :, None] - ranks(a)[:, None]) <= 1
                acc[r][0] += f.sum((1, 2)).mean() / (19 * 18 / 2); acc[r][1] += (f & near).sum(); acc[r][2] += f.sum()
    return {"drawn_contests_percent": round(100 * float(drawn), 2), **{r: {"per_pair_percent": round(100 * v[0] / 20, 3), "between_neighbours_percent": round(100 * v[1] / v[2], 1) if v[2] else None,
            "any_pair_percent_on_selection_families": round(100 * v[3] / 20, 2)} for r, v in acc.items()}}


def large(lo=13.0, m=10):
    D, X = data("v1"); rng = np.random.default_rng([4004, 13]); o, rnd = np.zeros((6, len(RULES))), 0.0
    for _ in range(40):
        A, P = draw(rng, D, np.ones(D["block"].max() + 1), 500, m, 30, pool_ok=D["size"] >= lo)
        o += np.stack([regret(D, X["family"], A, P, h) for h in range(6)]) / 40; y = D["Y"][P]; rnd += (y.max(1) - y.mean(1)).mean() / 40
    d = o.mean(0); return {"min_params_b": lo, "pool": m, "random": round(float(rnd), 2), **{r: round(float(d[i] - (d[0] if i else 0)), 2) for i, r in enumerate(RULES)}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=16); p.add_argument("--reps", type=int, default=1000); a = p.parse_args(); out = {}; R = {r: i for i, r in enumerate(RULES)}
    q = lambda x: [round(float(v), 3) for v in np.nanpercentile(x, [2.5, 97.5])]
    with ProcessPoolExecutor(a.workers) as ex:
        pr = {s: ex.submit(pairs, s) for s in PANEL}; lg = ex.submit(large)
        for s in PANEL:
            pt = rep((s, 0, 40, 500)); B = np.stack(list(ex.map(rep, [(s, b, 4, 250) for b in range(1, a.reps + 1)], chunksize=4)))
            np.savez_compressed(f"{ROOT}/results/extra_boot_{s}.npz", point=pt, boot=B.astype(np.float32), variants=np.array(VAR[s]), rules=np.array(RULES))
            F = pt.shape[1]; pick = np.random.default_rng(7).integers(0, F, (len(B), F)); m = lambda x: x.mean(-1); e = {}
            def con(name, f):          # f maps an array (..., variant, family, rule) to (..., family)
                x = f(B); e[name] = {"delta": round(float(m(f(pt))), 3), "A": q(m(x)), "B": q(m(np.take_along_axis(x, pick, 1)))}
            V = {v: i for i, v in enumerate(VAR[s])}
            con("mean: subtask - family", lambda z: z[..., V["subtask"], :, 0] - z[..., V["family"], :, 0])
            con("family: topsis_mm - topsis", lambda z: z[..., 0, :, R["topsis_mm"]] - z[..., 0, :, R["topsis"]])
            for v in VAR[s]:
                for r in RULES[1:10]: con(f"{v}: {r} - mean", lambda z: z[..., V[v], :, R[r]] - z[..., V[v], :, 0])
            e["level"] = {v: round(float(pt[V[v], :, 0].mean()), 3) for v in VAR[s]}
            e["by_family"] = {v: {f: {r: round(float(pt[V[v], h, R[r]] - (pt[V[v], h, 0] if r != "mean" else 0)), 2) for r in RULES[:10]} for h, f in enumerate(data(s)[0]["fams"])} for v in VAR[s]}
            out[s] = {**e, "reversal": pr[s].result()}; print(s, "done", flush=True)
        out["v1"]["large_models"] = lg.result()
    open(f"{ROOT}/results/extra.json", "w").write(json.dumps(out, indent=1).replace("NaN", "null"))   # undefined geometric mean on MTEB tasks; print("EXTRA FINISHED")
