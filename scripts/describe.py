"""Describe the data without scoring any rule: near-copies, family correlations, block sizes, score standard errors."""
import json, os, numpy as np, study as S
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
o = {}
for s in ("v1", "mteb", "v2"):
    D = S.load(s); Y, b = D["Y"], D["block"]; c = spearmanr(Y)[0]; iu = np.triu_indices(len(c), 1); n = np.bincount(b)
    d = cKDTree(Y).query(Y, 2, p=np.inf)[0][:, 1]
    o[s] = {"models": len(Y), "blocks": int(b.max() + 1), "largest_block_share": round(float(n.max() / n.sum()), 4),
            "share_models_with_neighbour_within_0.5_on_every_family": round(float((d <= .5).mean()), 4), "median_nearest_gap": round(float(np.median(d)), 3),
            "family_spearman_min_median_max": [round(float(f(c[iu])), 3) for f in (np.min, np.median, np.max)],
            "family_spearman": {f"{D['fams'][i]}~{D['fams'][j]}": round(float(c[i, j]), 3) for i, j in zip(*iu)}, "family_sd": dict(zip(D["fams"], Y.std(0).round(2).tolist()))}
items = {"ARC": 1172, "TruthfulQA": 817, "Winogrande": 1267, "GSM8K": 1319, "HellaSwag": 10042, "MMLU": 14042}
Y = S.load("v1"); o["v1"]["median_binomial_se_points"] = {f: round(float(np.median(100 * np.sqrt(Y["Y"][:, i] / 100 * (1 - Y["Y"][:, i] / 100) / items[f]))), 2) for i, f in enumerate(Y["fams"])}
json.dump(o, open(os.path.join(S.ROOT, "results", "describe.json"), "w"), indent=1); print(json.dumps(o, indent=1))
