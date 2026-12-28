"""Print the rows of the paper's result tables from results/*.csv, so that no number is typed by hand. usage: tables.py [NAME]"""
import json, os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = f"{ROOT}/results/"
NAME = {"mean": "Arithmetic mean", "geometric": "Geometric mean", "zscore": "z-score mean", "borda": "Borda", "copeland": "Copeland", "topsis": "TOPSIS", "edas": "EDAS",
        "vikor": "VIKOR", "anchor_z": "Anchored z-score", "anchor_pct": "Anchored percentile"}
CTRL = {"pc1": "First principal component", "geometric_s": "Geometric mean, shift 0.01", "topsis_mm": "TOPSIS, min--max", "vikor_0": "VIKOR, $v=0$", "vikor_1": "VIKOR, $v=1$"}
S = pd.read_csv(R + "summary.csv").set_index(["suite", "rule"]); A = pd.read_csv(R + "ablations.csv").set_index(["suite", "cell", "rule"]); H = json.load(open(R + "posthoc.json"))
RD = {"equivalent": "E", "inconclusive": "I", "better, not shown material": "B", "worse, not shown material": "W"}
n = lambda x, d=2: ("$-$" if round(x, d) < 0 else "") + f"{abs(x):.{d}f}"
iv = lambda a, b, d=2: f"[{n(a, d)}, {n(b, d)}]"


def regret():
    for r, l in NAME.items():
        c = [l]
        for s in ("v1", "mteb"):
            d = S.loc[(s, r)]; c += [n(d.regret)] + (["--", "--", "--"] if r == "mean" else [n(d.delta), iv(d.A_lo, d.A_hi) + " " + RD[d.reading_A], f"{d.p_holm:.3f}"])
        yield c


def reversal():
    for r in ("zscore", "borda", "copeland", "topsis", "edas", "vikor"):
        c = [NAME[r]]
        for s in ("v1", "mteb"):
            d = S.loc[(s, r)]; c += [f"{d.rev_remove:.1f} [{d.rev_remove_lo:.1f}, {d.rev_remove_hi:.1f}]", f"{d.win_remove:.1f}", f"{d.rev_copy:.1f}", f"{d.win_copy:.1f}"]
        yield c


def other():
    for r, l in NAME.items():
        c = [l]
        for s in ("v1", "mteb"):
            d = S.loc[(s, r)]; c += [f"{d.sregret:.2f}", f"{d.rho:.3f}", f"{100 * d.tie:.1f}", "--" if r == "mean" else f"{100 * H[s]['same_pick_as_mean'][r]:.0f}"]
        yield c


def v2():
    for r, l in NAME.items():
        d = S.loc[("v2", r)]; yield [l, n(d.regret), "--" if r == "mean" else n(d.delta), "--" if r == "mean" else iv(d.A_lo, d.A_hi), f"{d.rev_remove:.1f}", f"{d.win_remove:.1f}", f"{d.rho:.3f}"]


def controls():
    for r, l in CTRL.items():
        c = [l]
        for s in ("v1", "mteb"):
            d = S.loc[(s, r)]; c += [n(d.delta), iv(d.A_lo, d.A_hi), f"{d.rev_remove:.1f}"]
        yield c


CELLS = [("v1", "point", "Primary design"), ("v1", "zeros", "Exact zeros kept"), ("v1", "subtask", "Aggregate 62 subtasks"), ("v1", "free", "No block limit"), ("v1", "band", "6--9~B models, pools of 10"),
         ("v1", "pool5", "Pools of 5"), ("v1", "pool10", "Pools of 10"), ("v1", "pool40", "Pools of 40"), ("v1", "panel10", "Panel of 10"), ("v1", "panel25", "Panel of 25"), ("v1", "panel100", "Panel of 100"),
         ("v1", "age_old", "New pools, oldest panel"), ("v1", "age_new", "New pools, newest panel"),
         ("mteb", "point", "Primary design"), ("mteb", "altblock", "Blocks by organization"), ("mteb", "subtask", "Aggregate 41 tasks"), ("mteb", "free", "No block limit"),
         ("mteb", "pool5", "Pools of 5"), ("mteb", "pool10", "Pools of 10"), ("mteb", "pool40", "Pools of 40")]


def sensitivity():
    for s, c, l in CELLS:
        if (s, c) == ("mteb", "point"): yield None
        yield [l, n(A.loc[(s, c, "mean")].regret)] + ["--" if pd.isna(A.loc[(s, c, r)].delta) else n(A.loc[(s, c, r)].delta) for r in list(NAME)[1:]]


def poolsize():
    L = json.load(open(R + "leading.json"))
    for r in ("zscore", "borda", "copeland", "topsis", "edas", "vikor"):
        yield [NAME[r]] + [x for s in ("v1", "mteb") for x in [f"{A.loc[(s, c, r)].rev_remove:.1f}" for c in ("pool5", "pool10", "point", "pool40")] + [f"{L[s]['whole_table_removals'][r]['any_percent']:.1f}"]]


def leading():
    L = json.load(open(R + "leading.json")); suites = ("v1", "mteb", "v2")
    for f in ("quarter_mean", "quarter_borda"):
        if f != "quarter_mean": yield None
        yield ["Regret of the mean"] + [n(L[s][f]["regret"]["mean"]) for s in suites]
        yield ["Regret of a random pick"] + [n(L[s][f]["regret"]["random"]) for s in suites]
        for c, l in [(f"{r} - mean", NAME[r]) for r in list(NAME)[1:]] + [("anchor_z - zscore", "Anchored z $-$ pool z"), ("anchor_pct - borda", "Anchored pct. $-$ Borda")]:
            yield [l] + [n(L[s][f][c]["delta"]) + " " + iv(*L[s][f][c]["A"]) for s in suites]


def references():
    L = json.load(open(R + "leading.json"))
    for c, l in (("single", "One visible family"), ("median", "Median of visible scores"), ("fitted", "Weights fitted to hidden scores")):
        yield [l] + [x for s in ("v1", "mteb") for x in (n(L[s]["mixed"][f"{c} - mean"]["delta"]), iv(*L[s]["mixed"][f"{c} - mean"]["A"]), "--")]


def contrasts():
    E = json.load(open(R + "extra.json"))
    for key, l in (("mean: subtask - family", "Mean, subtask $-$ family level"), ("family: topsis_mm - topsis", "TOPSIS, min--max $-$ vector")):
        for q, name in (("A", f"{l} & A"), ("B", " & B")): yield [name] + [(n(E[s][key]["delta"]) + " " if q == "A" else "") + iv(*E[s][key][q]) for s in ("v1", "mteb", "v2")]


def normalized():
    E = json.load(open(R + "extra.json")); lv = lambda s: E[s]["level"]["normalized"]
    yield [NAME["mean"], n(lv("v1")), "--", "--", n(lv("v2")), "--", "--"]
    for r, l in list(NAME.items())[1:]:
        c = [l]
        for s in ("v1", "v2"):
            d = E[s][f"normalized: {r} - mean"]; c += [n(lv(s) + d["delta"]), n(d["delta"]), iv(*d["A"])]
        yield c


def rows(name): return "\n".join("\\midrule" if r is None else " & ".join(r) + r" \\" for r in globals()[name]())


if __name__ == "__main__":
    for t in sys.argv[1:] or ["regret", "reversal", "other", "v2", "controls", "sensitivity", "poolsize", "contrasts", "normalized", "leading", "references"]: print(f"== {t}\n{rows(t)}")
