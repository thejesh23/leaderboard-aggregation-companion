"""Collapse the bootstrap cells to one file per suite: results/boot_<suite>.npz (panel means, replicate x family x rule).

usage: pack.py    analyze.py reads the packed files when they exist, so the 3,000 raw cells need not be shipped.
"""
import glob, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
for s in ("v1", "mteb", "v2"):
    fs = sorted(glob.glob(f"{R}/cells/{s}__boot[0-9]*.npz")); out = {k: [] for k in ("regret", "sregret", "rho", "reversal", "random")}
    for f in fs:
        with np.load(f) as z:
            for k in out: out[k].append(z[k].mean(0))
    np.savez_compressed(f"{R}/boot_{s}.npz", **{k: np.stack(v) for k, v in out.items()}); print(s, len(fs), "replicates")
