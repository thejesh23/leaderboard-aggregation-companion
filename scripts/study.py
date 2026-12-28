"""Score aggregation rules on held-out selection regret and rank reversal.

usage: study.py [--workers N] [--reps B] [--only SUBSTRING] [--smoke]
Reads data/, writes one .npz per cell to results/cells/ (existing cells are skipped). No model inference.
"""
import argparse, os, time, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES = ["mean", "geometric", "zscore", "borda", "copeland", "topsis", "edas", "vikor", "anchor_z", "anchor_pct", "pc1",
         "geometric_s", "topsis_mm", "vikor_0", "vikor_1"]  # pc1 and the last four are controls, outside the tests
RELATIVE = {"zscore", "borda", "copeland", "topsis", "edas", "vikor", "topsis_mm", "vikor_0", "vikor_1"}
EPS = 1e-12


def load(suite, zeros=False, block="primary", level="family"):
    f = pd.read_csv(f"{ROOT}/data/{suite}_families.csv.gz", index_col=0)
    m = pd.read_csv(f"{ROOT}/data/{suite}_models.csv.gz", index_col=0, keep_default_na=False)
    keep = np.ones(len(f), bool) if zeros else (f > 0).all(axis=1).to_numpy()
    if suite != "mteb":
        size = pd.to_numeric(m.params_b, errors="coerce")
        keep &= (m.listed.astype(str) == "True").to_numpy()
        if suite == "v2": keep &= (m.flagged.astype(str) != "True").to_numpy()
        blk = m.arch + "|" + size.round(1).astype(str) if block == "primary" else m.declared_root
    else:
        size = pd.Series(np.nan, m.index)
        blk = m.declared_root if block == "primary" else m.org
    fams = list(f.columns)
    if level == "subtask":
        s = pd.read_csv(f"{ROOT}/data/{suite}_subtasks.csv.gz", index_col=0).loc[f.index]
        cols, owner = s.to_numpy(float), np.array([fams.index(c.split("|")[0]) for c in s.columns])
    else:
        cols, owner = f.to_numpy(float), np.arange(len(fams))
    return dict(Y=f.to_numpy(float)[keep], X=cols[keep], owner=owner, fams=fams,
                block=pd.factorize(blk[keep])[0], size=size.to_numpy()[keep], date=m.date.astype(str).to_numpy()[keep])


def ranks(a):
    """Mid-ranks along axis 1, higher score = higher rank."""
    return (a[:, :, None] > a[:, None]).sum(2) + .5 * (a[:, :, None] == a[:, None]).sum(2)


def score(Z, A, only=None):
    """Z: pools x models x criteria; A: panel x criteria. Higher is better for every rule."""
    k, out = Z.shape[2], {}
    want = lambda r: only is None or r in only
    if want("mean"): out["mean"] = Z.mean(2)
    if want("geometric"): out["geometric"] = np.log(Z + 1).mean(2)
    if want("geometric_s"): out["geometric_s"] = np.log(Z + .01).mean(2)   # smaller shift
    if want("zscore"):
        sd = Z.std(1, keepdims=True)
        out["zscore"] = ((Z - Z.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1)).mean(2)
    if want("borda"): out["borda"] = sum(ranks(Z[:, :, j]) for j in range(k)) / k
    if want("copeland"):
        w = sum((Z[:, :, None, j] > Z[:, None, :, j]).astype(np.int16) for j in range(k))
        out["copeland"] = np.sign(w - w.transpose(0, 2, 1)).sum(2).astype(float)
    if want("topsis"):
        rg = np.ptp(Z, 1)[:, None]
        for r, N in (("topsis", Z / (np.sqrt((Z ** 2).sum(1, keepdims=True)) + EPS)),
                     ("topsis_mm", (Z - Z.min(1, keepdims=True)) / np.where(rg > 0, rg, 1))):   # min-max normalization
            up = np.sqrt(((N - N.max(1, keepdims=True)) ** 2).sum(2)); dn = np.sqrt(((N - N.min(1, keepdims=True)) ** 2).sum(2))
            out[r] = dn / (up + dn + EPS)
    if want("edas"):
        a = Z.mean(1, keepdims=True) + EPS
        p, q = (np.maximum(0, Z - a) / a).mean(2), (np.maximum(0, a - Z) / a).mean(2)
        out["edas"] = (p / (p.max(1, keepdims=True) + EPS) + 1 - q / (q.max(1, keepdims=True) + EPS)) / 2
    if want("vikor"):
        r = np.ptp(Z, 1)[:, None]
        g = (Z.max(1, keepdims=True) - Z) / np.where(r > 0, r, 1) / k
        unit = lambda v: (v - v.min(1, keepdims=True)) / (np.ptp(v, 1)[:, None] + EPS)
        U, V = unit(g.sum(2)), unit(g.max(2))
        for r, v in (("vikor", .5), ("vikor_0", 0.), ("vikor_1", 1.)): out[r] = -(v * U + (1 - v) * V)
    if want("anchor_z") or want("pc1"):
        mu, sd = A.mean(0), A.std(0); sd = np.where(sd > 0, sd, 1); S = (Z - mu) / sd
        if want("anchor_z"): out["anchor_z"] = S.mean(2)
        if want("pc1"):
            v = np.linalg.eigh(np.cov(((A - mu) / sd).T).reshape(k, k))[1][:, -1]
            out["pc1"] = S @ (v * np.sign(v.sum() or 1))
    if want("anchor_pct"):
        out["anchor_pct"] = sum((np.searchsorted(s, Z[:, :, j], "left") + np.searchsorted(s, Z[:, :, j], "right")) / (2 * len(s))
                                for j, s in enumerate(np.sort(A, 0).T)) / k
    return {r: np.round(out[r], 9) for r in RULES if r in out}


def draw(rng, D, w, n, m, panel, unrestricted=False, pool_ok=None, panel_ok=None):
    """Panel (one model in each of `panel` blocks) and n pools from the other blocks; w = block weights."""
    b, idx = D["block"], np.arange(len(D["block"]))
    pool_ok = np.ones(len(b), bool) if pool_ok is None else pool_ok
    panel_ok = np.ones(len(b), bool) if panel_ok is None else panel_ok
    pick = lambda mask, blocks: np.array([rng.choice(idx[mask & (b == g)]) for g in blocks])
    can = np.unique(b[panel_ok]); can = can[w[can] > 0]
    pb = rng.choice(can, min(panel, len(can)), replace=False)
    A = pick(panel_ok, pb)
    rest = pool_ok & ~np.isin(b, pb) & (w[b] > 0)
    order = idx[rest][np.argsort(b[rest], kind="stable")]
    g, start, cnt = np.unique(b[order], return_index=True, return_counts=True)
    if unrestricted:
        return A, np.stack([rng.choice(order, m, replace=False) for _ in range(n)])
    if len(g) < m: raise ValueError(f"only {len(g)} blocks for pools of {m}")
    key = rng.exponential(size=(n, len(g))) / w[g]                # weighted sampling without replacement
    c = np.argpartition(key, m - 1, axis=1)[:, :m]
    return A, order[start[c] + (rng.random((n, m)) * cnt[c]).astype(int)]


def flips(s1, s2):
    return ((s1[:, :, None] > s1[:, None]) & (s2[:, :, None] < s2[:, None])).any((1, 2))


def cell(name, suite, rep, n, panels, m, panel, boot, reversal, zeros=False, block="primary", level="family",
         unrestricted=False, band=None, age=None):
    out = f"{ROOT}/results/cells/{name}.npz"
    if os.path.exists(out): return name, 0.0
    t0 = time.time(); D = load(suite, zeros, block, level)
    rng = np.random.default_rng([20261227, zlib.crc32(name.encode()), rep])
    nb, F, R = D["block"].max() + 1, len(D["fams"]), len(RULES)
    w = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float) if boot else np.ones(nb)
    pool_ok = panel_ok = None
    if band: pool_ok = (D["size"] >= band[0]) & (D["size"] <= band[1])
    if age:
        q = np.argsort(np.argsort(D["date"], kind="stable")) / len(D["date"])
        pool_ok = q >= .5; panel_ok = q < .25 if age == "old" else q >= .75
    reg, sreg, rho = (np.zeros((panels, F, R)) for _ in range(3))
    rnd, tie, trans = np.zeros((panels, F)), np.zeros((panels, F, R)), np.zeros((panels, F, 2))
    rv = np.zeros((panels, 4, R))
    for p in range(panels):
        A, P = draw(rng, D, w, n, m, panel, unrestricted, pool_ok, panel_ok)
        for h in range(F):
            keep, y = D["owner"] != h, D["Y"][P, h]
            best, ry = y.max(1), ranks(y); b = ry - ry.mean(1, keepdims=True)
            rnd[p, h] = (best - y.mean(1)).mean()
            for i, (r, s) in enumerate(score(D["X"][P][:, :, keep], D["X"][A][:, keep]).items()):
                top = s == s.max(1, keepdims=True); d = best - (y * top).sum(1) / top.sum(1)
                a = ranks(s); a -= a.mean(1, keepdims=True)
                reg[p, h, i], sreg[p, h, i] = d.mean(), (d / (y.std(1) + EPS)).mean()
                rho[p, h, i] = ((a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1) + EPS)).mean()
                tie[p, h, i] = (top.sum(1) > 1).mean()
            YA = D["Y"][A]; kept = [j for j in range(F) if j != h]; C = lambda u, v: np.corrcoef(u, v)[0, 1]
            trans[p, h, 0] = np.mean([C(YA[:, j], YA[:, [l for l in kept if l != j]].mean(1)) for j in kept])
            trans[p, h, 1] = C(YA[:, h], YA[:, kept].mean(1))
        if reversal:
            Z, AX, rows = D["X"][P], D["X"][A], np.arange(n)
            full = score(Z, AX); gone = rng.integers(0, m, n)
            K = np.array([np.delete(np.arange(m), j) for j in range(m)])[gone]
            Zr = np.take_along_axis(Z, K[:, :, None], 1)
            src = rng.integers(0, m, n); copy = np.clip(Z[rows, src] + rng.normal(0, .5, (n, Z.shape[2])), 0, 100)
            Zc = np.concatenate([Z, copy[:, None]], 1)
            less, more = score(Zr, AX, RELATIVE), score(Zc, AX, RELATIVE)
            for i, r in enumerate(RULES):
                if r not in RELATIVE: continue
                s = full[r]; sk = np.take_along_axis(s, K, 1); win = s.argmax(1)
                lost = lambda t, u: ~((t == t.max(1, keepdims=True)) & (u == u.max(1, keepdims=True))).any(1)
                stay = gone != win
                rv[p, 0, i], rv[p, 1, i] = flips(sk, less[r]).mean(), lost(sk, less[r])[stay].mean()
                rv[p, 2, i], rv[p, 3, i] = flips(s, more[r][:, :m]).mean(), lost(s, more[r][:, :m]).mean()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, regret=reg, sregret=sreg, rho=rho, tie=tie, random=rnd, transfer=trans, reversal=rv,
                        fams=np.array(D["fams"]), rules=np.array(RULES), n=n, m=m)
    os.replace(tmp, out)
    return name, time.time() - t0


def cells(B):
    S = {"v1": 50, "v2": 50, "mteb": 30}
    for s, a in S.items():
        base = dict(suite=s, rep=0, n=500, panels=40, m=20, panel=a, boot=False, reversal=True)
        yield {"name": f"{s}__point", **base}
        yield {"name": f"{s}__zeros", **base, "zeros": True}
        if s != "v1": yield {"name": f"{s}__altblock", **base, "block": "alt"}
        yield {"name": f"{s}__subtask", **base, "level": "subtask"}
        yield {"name": f"{s}__free", **base, "unrestricted": True}
        for m in (5, 10, 40): yield {"name": f"{s}__pool{m}", **base, "m": m}
        if s != "mteb":
            for a2 in (10, 25, 100): yield {"name": f"{s}__panel{a2}", **base, "panel": a2}
            yield {"name": f"{s}__band", **base, "band": (6, 9), "m": 10, "panel": 30}
            for g in ("old", "new"): yield {"name": f"{s}__age_{g}", **base, "age": g, "panel": 30}
        for b in range(B):
            yield {"name": f"{s}__boot{b:04d}", **base, "rep": b + 1, "n": 250, "panels": 4, "boot": True}


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=16); p.add_argument("--reps", type=int, default=1000)
    p.add_argument("--only", default=""); p.add_argument("--smoke", action="store_true"); a = p.parse_args()
    todo = [c for c in cells(a.reps) if a.only in c["name"]]
    if a.smoke:
        ROOT_RES = "smoke_"; todo = [{**c, "name": ROOT_RES + c["name"], "n": 20, "panels": 1} for c in todo]
    todo.sort(key=lambda c: -c["n"] * c["panels"] * c["m"])
    t, bad = time.time(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(cell, **c): c["name"] for c in todo}
        for i, f in enumerate(as_completed(fut), 1):
            try: name, sec = f.result()
            except Exception as e: bad += 1; print("FAILED", fut[f], repr(e), flush=True); continue
            if i % 200 == 0 or "boot" not in name: print(f"{i}/{len(todo)} {name} {sec:.1f}s", flush=True)
    print(f"DONE cells={len(todo)} failed={bad} wall={time.time() - t:.0f}s", flush=True)
