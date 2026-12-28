"""Draw the two figures of the paper from results/*.csv. usage: figures.py [OUTDIR]"""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "..", "figures")
os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#dddddd", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "axes.linewidth": .6})
NAME = {"geometric": "Geometric mean", "zscore": "z-score mean", "borda": "Borda", "copeland": "Copeland", "topsis": "TOPSIS", "edas": "EDAS",
        "vikor": "VIKOR", "anchor_z": "Anchored z-score", "anchor_pct": "Anchored percentile"}
SUITE = {"v1": "Open LLM Leaderboard v1", "mteb": "MTEB (English)"}
S = pd.read_csv(f"{ROOT}/results/summary.csv").set_index(["suite", "rule"]); P = pd.read_csv(f"{ROOT}/results/per_family.csv")


def clean(ax):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.set_axisbelow(True)


fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.75), sharey=True, sharex=True)
for ax, s in zip(axes, SUITE):
    ax.axvspan(-1, 1, color="#f1f1f1", lw=0); ax.axvline(0, color=MUTED, lw=.8)
    for i, r in enumerate(NAME):
        d = S.loc[(s, r)]
        ax.plot([d.B_lo, d.B_hi], [i, i], color=BLUE, lw=.9, solid_capstyle="butt"); ax.plot([d.A_lo, d.A_hi], [i, i], color=BLUE, lw=3, solid_capstyle="butt")
        ax.plot(d.delta, i, "o", ms=5, mfc="white", mec=BLUE, mew=1.3)
    ax.set_title(SUITE[s], fontsize=9); clean(ax); ax.set_xlim(-1.45, 2.0); ax.set_xticks([-1, 0, 1, 2])
axes[0].set_yticks(range(len(NAME)), list(NAME.values())); axes[0].invert_yaxis()
fig.supxlabel("Regret relative to the arithmetic mean (points); left is better", fontsize=9, y=.015); fig.tight_layout(pad=.4, w_pad=1, rect=(0, .045, 1, 1)); fig.savefig(f"{OUT}/fig_regret.pdf"); plt.close(fig)

rules = ["mean"] + list(NAME); fig, axes = plt.subplots(2, 1, figsize=(5.0, 3.7), sharex=True, gridspec_kw={"height_ratios": [6, 7]})
for ax, s in zip(axes, SUITE):
    q = P[(P.suite == s) & P.rule.isin(rules)]; order = q[q.rule == "mean"].sort_values("regret").family.tolist()
    for i, f in enumerate(order):
        v = q[q.family == f]; ax.plot([v.regret.min(), v.regret.max()], [i, i], color=BLUE, lw=5, solid_capstyle="butt")
        ax.plot(v[v.rule == "mean"].regret, i, "|", ms=10, mew=1.4, color=INK); ax.plot(v.random.iloc[0], i, "D", ms=5, mfc="white", mec=ORANGE, mew=1.3)
    label = {"PairClassification": "Pair classification"}
    ax.set_yticks(range(len(order)), [label.get(f, f) for f in order]); ax.set_xscale("log"); ax.set_title(SUITE[s], fontsize=9, loc="left"); clean(ax)
    ax.grid(axis="x", color=GRID, lw=.5); ax.set_xlim(.25, 60); ax.set_ylim(-.6, len(order) - .4)
axes[1].set_xticks([.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"]); axes[1].minorticks_off(); axes[0].tick_params(axis="x", which="both", length=0)
axes[1].set_xlabel("Regret on the hidden family (points, log scale)")
h = [plt.Line2D([], [], color=BLUE, lw=5), plt.Line2D([], [], color=INK, marker="|", ms=10, mew=1.4, ls=""), plt.Line2D([], [], marker="D", ms=5, mfc="white", mec=ORANGE, mew=1.3, ls="")]
fig.legend(h, ["range of the ten rules", "arithmetic mean", "random pick"], loc="upper center", ncol=3, frameon=False, fontsize=8.5)
fig.tight_layout(pad=.4, rect=(0, 0, 1, .92)); fig.savefig(f"{OUT}/fig_families.pdf"); plt.close(fig)
