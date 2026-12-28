"""Analyses added after the independent review (not in ANALYSIS_PLAN.md; see DEPARTURES.md). Post hoc, unadjusted. No model inference.

usage: leading.py [--workers N] [--reps B] [--removals N]    writes results/leading_boot_<suite>.npz and results/leading.json
1. Pools of leading models. For each hidden family, models are filtered by the VISIBLE families only, once on the whole suite: the top quarter or top half
   by the arithmetic mean or by Borda. In the "own" designs the anchor panel comes from the same leading models instead of the whole suite.
2. Rules computed once on the whole table (hidden family removed), after which the user picks the best member of the pool.
3. References: choosing by one visible family (averaged over the choice), by the median of the visible scores, and by least-squares weights fitted to the
   hidden scores of all models, each lineage block weighted equally (supervised, and optimistic because the pool is in the fit).
4. Rank reversal when single models are removed from the whole table.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import rankdata
from study import ROOT, RULES, RELATIVE, load, draw, score, flips
REL = [r for r in RULES if r in RELATIVE]
# setting: share kept, filter, pool size, panel size, panel from the leading models only
SET = {s: {"mixed": (1.0, "mean", 20, 50, False)} for s in ("v1", "v2")}
for s in SET:
    for f in ("mean", "borda"):
        SET[s].update({f"quarter_{f}": (.25, f, 10, 30, False), f"half_{f}": (.5, f, 20, 50, False), f"quarter_{f}_own": (.25, f, 10, 15, True), f"half_{f}_own": (.5, f, 20, 30, True)})
SET["mteb"] = {"mixed": (1.0, "mean", 20, 30, False)}          # far fewer blocks, hence smaller pools and panels
for f in ("mean", "borda"): SET["mteb"].update({f"quarter_{f}": (.25, f, 5, 10, False), f"half_{f}": (.5, f, 10, 20, False), f"half_{f}_own": (.5, f, 10, 10, True)})
COLS = RULES + [f"table:{r}" for r in REL] + ["single", "median", "fitted", "random"]
_c = {}


def leading(Y, h, q, f):
    V = np.delete(Y, h, 1); sc = V.mean(1) if f == "mean" else np.stack([rankdata(c) for c in V.T]).mean(0)
    return sc >= np.quantile(sc, 1 - q)


def data(s):
    if s not in _c:
        D = load(s); t = np.load(f"{ROOT}/results/cells/table_{s}.npy"); F = len(D["fams"])
        _c[s] = D, t, {(q, f, h): leading(D["Y"], h, q, f) for q, f, *_ in SET[s].values() for h in range(F)}
    return _c[s]


def table(a):
    s, h = a; D = load(s); V = np.delete(D["Y"], h, 1); o = score(V[None], V[:2], RELATIVE); return np.stack([o[r][0] for r in REL])


def rep(a):
    s, b, panels, n = a; D, T, ok = data(s); Y, blk = D["Y"], D["block"]; nb, F = blk.max() + 1, len(D["fams"]); size = np.bincount(blk)
    w = np.bincount(np.random.default_rng([4004, 5, b]).integers(0, nb, nb), minlength=nb).astype(float) if b else np.ones(nb)
    out, retries = np.zeros((len(SET[s]), F, len(COLS))), 0; sq = np.sqrt(w[blk] / size[blk])[:, None]
    fit = [np.linalg.lstsq(np.c_[np.ones(len(Y)), np.delete(Y, h, 1)] * sq, Y[:, h] * sq[:, 0], rcond=None)[0][1:] for h in range(F)]
    for i, (q, f, m, panel, own) in enumerate(SET[s].values()):
        rng = np.random.default_rng([4004, 6, list(SET).index(s), b, i])
        for h in range(F):
            k = np.arange(F) != h; mask = ok[q, f, h]
            for _ in range(panels):
                for attempt in range(200):
                    try: A, P = draw(rng, D, w, n, m, panel, pool_ok=mask, panel_ok=mask if own else None); break
                    except ValueError: retries += 1
                else: raise RuntimeError(f"no feasible draw: {s} {b} {i} {h}")
                y, Z = Y[P, h], Y[P][:, :, k]; best = y.max(1)
                def reg(x): t = x == x.max(1, keepdims=True); return (best - (y * t).sum(1) / t.sum(1)).mean()
                o = [reg(x) for x in score(Z, Y[A][:, k]).values()] + [reg(T[h, j][P]) for j in range(len(REL))]
                o += [np.mean([reg(Z[:, :, j]) for j in range(F - 1)]), reg(np.median(Z, 2)), reg(np.round(Z @ fit[h], 9)), (best - y.mean(1)).mean()]
                out[i, h] += np.array(o) / panels
    return out, retries


def remove(a):
    """Remove model q from the whole table (all families); per rule: reversed pairs, any reversed pair with a former top-ten member, winner changed."""
    s, q = a; Y = load(s)["Y"]; keep = np.arange(len(Y)) != q; o = np.zeros((len(REL), 3))
    full, less = _full[s], score(Y[keep][None], Y[:2], RELATIVE)
    for i, r in enumerate(REL):
        x, y = full[r][0][keep], less[r][0]; c = 0; top = np.argsort(-x, kind="stable")[:10]
        for j in range(0, len(x), 512): c += ((x[j:j + 512, None] > x) & (y[j:j + 512, None] < y)).sum()
        t = ((x[top][:, None] > x) & (y[top][:, None] < y)) | ((x[top][:, None] < x) & (y[top][:, None] > y))
        won = full[r][0][q] < full[r][0].max(); o[i] = c, t.any(), won and not ((x == x.max()) & (y == y.max())).any()
    return o


def init(): global _full; _full = {s: score((Y := load(s)["Y"])[None], Y[:2], RELATIVE) for s in SET}


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=16); p.add_argument("--reps", type=int, default=1000); p.add_argument("--removals", type=int, default=200)
    p.add_argument("--point", type=int, nargs=2, default=(40, 500)); a = p.parse_args(); out = {}; J = {c: i for i, c in enumerate(COLS)}; os.makedirs(f"{ROOT}/results/cells", exist_ok=True)
    qt = lambda x: [round(float(v), 3) for v in np.percentile(x, [2.5, 97.5])]
    with ProcessPoolExecutor(a.workers) as ex:
        for s in SET: np.save(f"{ROOT}/results/cells/table_{s}.npy", np.stack(list(ex.map(table, [(s, h) for h in range(len(load(s)["fams"]))]))))
        for s in SET:
            f0 = ex.submit(rep, (s, 0, *a.point)); res = list(ex.map(rep, [(s, b, 4, 250) for b in range(1, a.reps + 1)], chunksize=4)); pt, _ = f0.result()
            B = np.stack([r[0] for r in res]); F = pt.shape[1]; pick = np.random.default_rng(7).integers(0, F, (len(B), F)); e = out[s] = {"redrawn_panels": int(sum(r[1] for r in res))}
            np.savez_compressed(f"{ROOT}/results/leading_boot_{s}.npz", point=pt, boot=B.astype(np.float32), settings=np.array(list(SET[s])), cols=np.array(COLS), fams=np.array(load(s)["fams"]))
            for i, name in enumerate(SET[s]):
                d = e[name] = {"regret": {c: round(float(pt[i, :, j].mean()), 3) for c, j in J.items()}}
                def con(label, u, v):
                    x = B[:, i, :, J[u]] - B[:, i, :, J[v]]; z = pt[i, :, J[u]] - pt[i, :, J[v]]
                    d[label] = {"delta": round(float(z.mean()), 3), "A": qt(x.mean(1)), "B": qt(np.take_along_axis(x, pick, 1).mean(1)), "by_family": [round(float(g), 2) for g in z]}
                for c in COLS[1:-1]: con(f"{c} - mean", c, "mean")
                con("anchor_z - zscore", "anchor_z", "zscore"); con("anchor_pct - borda", "anchor_pct", "borda")
            print(s, "done, panels redrawn:", e["redrawn_panels"], flush=True)
    rng = np.random.default_rng([4004, 8])
    with ProcessPoolExecutor(min(a.workers, 8), initializer=init) as ex:          # n x n comparisons: fewer processes to bound memory
        for s in SET:
            n = len(load(s)["Y"]); qs = np.arange(n) if n <= a.removals else rng.choice(n, a.removals, replace=False)
            x = np.stack(list(ex.map(remove, [(s, int(q)) for q in qs]))); pairs = (n - 1) * (n - 2) / 2
            out[s]["whole_table_removals"] = {"models": n, "removals": len(qs), **{r: {"any_percent": round(100 * float((x[:, i, 0] > 0).mean()), 1), "median_pairs": float(np.median(x[:, i, 0])),
                "per_pair_percent": round(100 * float(x[:, i, 0].mean() / pairs), 6), "top_ten_percent": round(100 * float(x[:, i, 1].mean()), 1), "winner_changes": int(x[:, i, 2].sum())} for i, r in enumerate(REL)}}
    json.dump(out, open(f"{ROOT}/results/leading.json", "w"), indent=1); print("LEADING FINISHED")
