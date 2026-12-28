"""Rank correlations behind the transfer paragraph. usage: transfer_stats.py   reads results/transfer.csv, writes results/transfer_stats.json
planned: agreement among the retained families against realised regret of the mean (ANALYSIS_PLAN.md)
posthoc: the same agreement, and the agreement of the hidden family with the retained average, against the share of random regret removed"""
import json, os
import pandas as pd
from scipy.stats import spearmanr
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t = pd.read_csv(f"{ROOT}/results/transfer.csv"); out = {}
for name, d in (("v1_mteb", t[t.suite != "v2"]), ("all_three", t)):
    c = lambda a, b: [round(float(v), 3) for v in spearmanr(d[a], d[b])]
    out[name] = {"families": len(d), "planned_retained_vs_regret": c("retained_corr", "regret_mean_rule"), "posthoc_retained_vs_share_removed": c("retained_corr", "gain_share"),
                 "posthoc_heldout_vs_regret": c("heldout_corr", "regret_mean_rule"), "posthoc_heldout_vs_share_removed": c("heldout_corr", "gain_share")}
json.dump(out, open(f"{ROOT}/results/transfer_stats.json", "w"), indent=1); print(json.dumps(out, indent=1))
