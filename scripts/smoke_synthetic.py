"""Plumbing and timing check on SYNTHETIC scores shaped like the real suites; prints no real result."""
import time, tempfile, os, numpy as np, study as S
def fake(suite, zeros=False, block="primary", level="family"):
    rng = np.random.default_rng(1); n, F, B = {"v1": (6197, 6, 265), "v2": (4373, 6, 388), "mteb": (130, 7, 97)}[suite]
    g = rng.normal(size=(n, 1)); Y = np.clip(50 + 10 * g + 8 * rng.normal(size=(n, F)), 1, 99)
    sub = 1 if level == "family" else 6
    X = np.clip(np.repeat(Y, sub, 1) + (sub > 1) * rng.normal(0, 3, (n, F * sub)), 1, 99)
    return dict(Y=Y, X=X, owner=np.repeat(np.arange(F), sub), fams=[f"f{i}" for i in range(F)], block=np.concatenate([np.arange(B), rng.integers(0, B, n - B)]),
                size=rng.uniform(1, 12, n), date=np.array([f"2024-{x:02d}-01" for x in rng.integers(1, 13, n)]))
S.load = fake
with tempfile.TemporaryDirectory() as t:
    S.ROOT = t; done = 0; tm = {}
    for c in S.cells(1):
        small = {**c, "n": 20, "panels": 1}
        S.cell(**small); done += 1
    for s in ("v1", "mteb"):
        c = next(c for c in S.cells(1) if c["name"] == f"{s}__boot0000"); c["name"] += "_t"; tm[s] = S.cell(**c)[1]
        r = np.load(f"{t}/results/cells/{c['name']}.npz"); assert np.isfinite(r["regret"]).all() and (r["regret"] >= 0).all() and r["reversal"][:, 0, 0].max() == 0
    c = next(c for c in S.cells(1) if c["name"] == "v1__point"); tm["point(2 of 40 panels)"] = S.cell(**{**c, "name": "pt", "panels": 2})[1]
print("cells run", done, "| seconds per bootstrap cell:", {k: round(v, 2) for k, v in tm.items()})
