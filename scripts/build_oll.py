"""Build model x subtask score matrices from the archived Open LLM Leaderboard result files.

usage: build_oll.py {v1|v2} RAW_DIR CONTENTS_PARQUET OUT_DIR
RAW_DIR is a clone of open-llm-leaderboard-old/results (v1, commit 23474373) or
open-llm-leaderboard/results (v2, commit aa81ecc3). For each model and task the newest result wins.
"""
import sys, json, glob, os, re
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

SUITE, RAW, CONTENTS, OUT = sys.argv[1:5]


def v1_task(k, v):
    m = re.match(r"harness\|(.+?)\|\d+$", k)
    if not m:
        return None
    t = m.group(1)
    if t == "arc:challenge": return ("ARC", "arc", v.get("acc_norm"))
    if t == "hellaswag": return ("HellaSwag", "hellaswag", v.get("acc_norm"))
    if t.startswith("hendrycksTest-"): return ("MMLU", t[14:], v.get("acc"))
    if t == "truthfulqa:mc": return ("TruthfulQA", "mc2", v.get("mc2"))
    if t == "winogrande": return ("Winogrande", "winogrande", v.get("acc"))
    if t == "gsm8k": return ("GSM8K", "gsm8k", v.get("acc"))
    return None


def v2_task(k, v):
    t = k.replace("leaderboard_", "")
    if t == "ifeval":  # the leaderboard averages the two strict accuracies
        a, b = v.get("prompt_level_strict_acc,none"), v.get("inst_level_strict_acc,none")
        return ("IFEval", "ifeval", None if a is None or b is None else (a + b) / 2)
    if t == "math_hard": return ("MATH", "GROUP", v.get("exact_match,none"))  # sample-weighted group score
    if t == "gpqa": return ("GPQA", "GROUP", v.get("acc_norm,none"))
    if t == "mmlu_pro": return ("MMLU-Pro", "mmlu_pro", v.get("acc,none"))
    if t.startswith("bbh_"): return ("BBH", t[4:], v.get("acc_norm,none"))
    if t.startswith("math_"): return ("MATH", t[5:], v.get("exact_match,none"))
    if t.startswith("gpqa_"): return ("GPQA", t[5:], v.get("acc_norm,none"))
    if t.startswith("musr_"): return ("MuSR", t[5:], v.get("acc_norm,none"))
    return None


def parse(path):
    model = "/".join(path.split(os.sep)[-3:-1])
    stamp = os.path.basename(path)[8:-5]
    try:
        r = json.load(open(path))["results"]
    except Exception:
        return [(model, stamp, "PARSE_ERROR", "", np.nan)]
    f = v1_task if SUITE == "v1" else v2_task
    rows = []
    for k, v in r.items():
        t = f(k, v)
        if t and isinstance(t[2], (int, float)) and np.isfinite(t[2]):
            rows.append((model, stamp, t[0], t[1], 100 * float(t[2])))
    return rows


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(RAW, "*", "*", "results*.json")))
    with ProcessPoolExecutor(6) as ex:
        rows = [r for rs in ex.map(parse, files, chunksize=64) for r in rs]
    d = pd.DataFrame(rows, columns=["model", "stamp", "family", "subtask", "score"])
    bad = (d.family == "PARSE_ERROR").sum()
    d = d[d.family != "PARSE_ERROR"].sort_values("stamp").groupby(["model", "family", "subtask"], as_index=False).last()
    M = d.pivot(index="model", columns=["family", "subtask"], values="score").sort_index(axis=1)
    full = M.dropna()
    c = pd.read_parquet(CONTENTS)
    c = c.sort_values("eval_name").drop_duplicates("fullname", keep="last").set_index("fullname")
    meta = pd.DataFrame(index=full.index)
    meta["listed"] = meta.index.isin(c.index)
    j = c.reindex(full.index)
    if SUITE == "v2":  # in the v1 table every row is flagged True, so the column carries no information
        meta["flagged"] = j["Flagged"].eq(True)
        meta["merged"] = j["Merged"].eq(True)
    meta["arch"] = j["Architecture"].fillna("").astype(str)
    meta["params_b"] = j["#Params (B)"]
    meta["date"] = (j["date"] if SUITE == "v1" else j["Submission Date"]).astype(str).str[:10]
    if SUITE == "v2":
        base = {k: v for k, v in c["Base Model"].fillna("").items() if v and v != "Removed"}
        def root(m):
            seen = set()
            while m in base and base[m] != m and m not in seen:
                seen.add(m); m = base[m]
            return m.lower()
        meta["declared_root"] = [root(m) for m in full.index]
    full.columns = [f"{a}|{b}" for a, b in full.columns]
    meta.to_csv(os.path.join(OUT, f"{SUITE}_models.csv.gz"))
    grp = [x for x in full.columns if x.endswith("|GROUP")]
    sub = full.drop(columns=grp)
    fam = sub.T.groupby([x.split("|")[0] for x in sub.columns]).mean().T
    for x in grp: fam[x.split("|")[0]] = full[x]
    fam.round(4).to_csv(os.path.join(OUT, f"{SUITE}_families.csv.gz"))
    print(SUITE, "files", len(files), "unparsed", bad, "models", len(M), "complete", len(full),
          "listed", int(meta.listed.sum()), "flagged", int(meta.flagged.sum()) if SUITE == "v2" else "n/a",
          "subtasks", sub.shape[1], "arch-size blocks", meta[meta.listed].groupby(["arch", meta.params_b.round(1)]).ngroups)
    sub.round(4).to_csv(os.path.join(OUT, f"{SUITE}_subtasks.csv.gz"))
    print("zero scores by family:", (fam == 0).sum().to_dict())
    print(fam.describe().loc[["mean", "min", "50%", "max"]].round(1).to_string())
    pub = {"v1": ["ARC", "HellaSwag", "MMLU", "TruthfulQA", "Winogrande", "GSM8K"], "v2": ["IFEval", "BBH", "MATH", "GPQA", "MuSR", "MMLU-Pro"]}[SUITE]
    col = {"v1": {k: k for k in pub}, "v2": {"IFEval": "IFEval Raw", "BBH": "BBH Raw", "MATH": "MATH Lvl 5 Raw", "GPQA": "GPQA Raw", "MuSR": "MUSR Raw", "MMLU-Pro": "MMLU-PRO Raw"}}[SUITE]
    for k in pub:
        p = j[col[k]].astype(float) * (100 if SUITE == "v2" else 1)
        e = (fam[k] - p).abs().dropna()
        print(f"  check vs published table {k:11s} n={len(e)} median|diff|={e.median():.3f} share<=0.5={(e <= .5).mean():.3f}")
