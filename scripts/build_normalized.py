"""Chance-normalized family scores, added after review round 1.

usage: build_normalized.py CONTENTS_V2_PARQUET OUT_DIR
v2: the leaderboard's own normalized columns (the ones it averages), for the models of v2_families.csv.gz.
v1: published no normalized scores, so 100 (x - c) / (100 - c) with c the chance level of the multiple-choice families.
Scores below chance are set to 0, as in the v2 table.
"""
import sys
import pandas as pd
C, OUT = sys.argv[1:3]
c = pd.read_parquet(C).sort_values("eval_name").drop_duplicates("fullname", keep="last").set_index("fullname")
raw = pd.read_csv(f"{OUT}/v2_families.csv.gz", index_col=0)
col = {"BBH": "BBH", "GPQA": "GPQA", "IFEval": "IFEval", "MATH": "MATH Lvl 5", "MMLU-Pro": "MMLU-PRO", "MuSR": "MUSR"}
n = c.reindex(raw.index)[[col[k] for k in raw.columns]].astype(float); n.columns = raw.columns
print("v2 rows", len(n), "missing", int(n.isna().any(axis=1).sum()), "below 0:", int((n < 0).sum().sum())); print(n.describe().loc[["mean", "std", "min", "max"]].round(2).to_string())
n.round(4).to_csv(f"{OUT}/v2_normalized.csv.gz")
v = pd.read_csv(f"{OUT}/v1_families.csv.gz", index_col=0); chance = {"ARC": 25, "HellaSwag": 25, "MMLU": 25, "Winogrande": 50}
for k, x in chance.items(): v[k] = 100 * (v[k] - x) / (100 - x)
print("v1 below chance:", (v < 0).sum().to_dict()); v.clip(lower=0).round(4).to_csv(f"{OUT}/v1_normalized.csv.gz")
