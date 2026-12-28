# Companion archive

**Choosing a Language Model from a Leaderboard: Held-Out Regret and Rank Reversal of Ten Aggregation Rules** (T. Avula). Scores ten aggregation rules on (1) the regret of the model they pick for a hidden benchmark family and
(2) how often they reverse an untouched pair when another model is removed or a near-copy is added.

## Layout
| Path | Content |
|---|---|
| `ANALYSIS_PLAN.md` | hypotheses, margin and readings, fixed before v1 and MTEB were scored; dated amendments |
| `DEPARTURES.md` | what differs from the plan, and which analyses were added after the results were seen |
| `DATA_AVAILABILITY.md`, `THIRD_PARTY.md` | sources and revisions of the scores; what each source says about its license |
| `references.bib` | bibliography of the paper |
| `data/` | family scores, subtask scores and model metadata for v1, v2 and MTEB; chance-normalized family scores for v1 and v2 |
| `scripts/study.py` | rules, pool and panel sampling, study grid |
| `scripts/test_rules.py` | each rule against a separate implementation of its formula; dominance, reversal and sampling checks |
| `scripts/analyze.py` | summary tables, tests and readings |
| `scripts/posthoc.py`, `scripts/example.py` | analyses added after the results were seen; the opening example of the paper |
| `scripts/extra.py` | analyses prompted by an internal review: paired contrasts, chance-normalized input, reversals per pair, drawn contests, large-model pools |
| `scripts/leading.py`, `scripts/top_pair.py` | analyses prompted by an independent review: pools of leading models, rules computed on the whole table, three reference points, single-model removals from the whole table; which pair swaps in the TOPSIS top ten on v2 |
| `scripts/describe.py`, `scripts/transfer_stats.py` | suite statistics; rank correlations behind the transfer paragraph |
| `scripts/tables.py`, `scripts/figures.py` | rows of every result table, both figures |
| `scripts/build_oll.py`, `scripts/build_mteb.py`, `scripts/build_normalized.py` | build `data/` from the public archives |
| `scripts/pack.py` | collapse raw bootstrap cells into `results/boot_*.npz` |
| `scripts/run_all.sh`, `scripts/studio_*.sh` | launchers; the second kind was used on a shared workstation, assumes its folder layout, and is not needed to reproduce anything |
| `results/` | point and sensitivity cells, packed bootstrap (`boot_*.npz`, `extra_boot_*.npz`, `leading_boot_*.npz`), `extra.json`, `leading.json`, `describe.json`, `transfer_stats.json`, `summary.csv`, `per_family.csv`, `ablations.csv`, `transfer.csv`, `tests.json`, `posthoc.json`; logs of the runs (`run.log`, `extra.log`, `leading.log`) |
| `pilot/` | the exploratory pilot on v2 |

## Reproduce
Install `requirements.txt` (Python 3.12; the reported run used Python 3.9 and `requirements-run.txt`). From this folder:

```bash
python3 scripts/test_rules.py
python3 scripts/analyze.py
python3 scripts/posthoc.py
python3 scripts/transfer_stats.py
python3 scripts/tables.py
```

The full grid is CPU only (73 s with 16 processes on one workstation): `sh scripts/run_all.sh` skips every cell that already exists, so remove
`results/cells/` and `results/boot_*.npz` first to recompute everything, then run `scripts/pack.py`.
`python3 scripts/extra.py --workers 16 --reps 1000` recomputes the first set of added analyses, and `python3 scripts/leading.py --workers 16 --reps 1000` the second (under 4 minutes with 16 processes).

## Claims and evidence
| Claim | Paper | Evidence |
|---|---|---|
| No rule shown to be materially better or worse than the mean in mixed pools | Table 4, Fig. 1 | `results/summary.csv` (delta, A_lo, A_hi, B_lo, B_hi, p_holm) |
| Five of six pool-dependent rules reverse in 11-24% of removals from pools of 20 | Table 6 | `results/summary.csv` (rev_remove) |
| Whole-table removals and whole-table rules | Section 5.6, Table 7 | `results/leading.json` (`whole_table_removals`, `mixed`: `table:...`) |
| Among leading models, Borda does better than the mean on v1 only | Section 5.7, Table 12 | `results/leading.json` (`quarter_*`, `half_*`; `*_own`: panel drawn from the leading models) |
| Single-family, median and fitted references | Table 10 | `results/leading.json` (`mixed`: `single`, `median`, `fitted`) |
| Anchoring costs less than one point in mixed pools | Section 5.3 | `results/tests.json` (H2) |
| Regret differs more between hidden families than between rules | Section 5.4 | `results/posthoc.json`, `results/per_family.csv` |
| Subtask averaging costs more on v1 only; min-max normalization brings TOPSIS closer to the mean on v1 only | Section 5.4 | `results/extra.json` |
| Chance-normalized scores | Section 5.5 | `results/extra.json` (`normalized: ...`) |
| Copeland cannot reverse when no contest is drawn | Fact 3 | proof in the paper; `results/posthoc.json` (noise check) |

## Known numeric warnings
`results/run.log` shows floating-point warnings from two sources: `matmul` in NumPy 2.0.2 on macOS, with finite and machine-independent results, and logarithms of negative scores. Three MTEB
task scores are negative, so the geometric mean is undefined in the cell `mteb__subtask` only.

## When the plan was fixed
The plan, the matrices and the code were committed to the author's private repository on 2026-12-27 before v1 and MTEB were scored. That history is not public and the plan was not registered with a
third party, so the order of events rests on the author's word. `results/RUN_COMMIT.txt` names the private commit used for the main run.

## License
Code: MIT. Results and text: CC BY 4.0. The upstream scores in `data/` are not relicensed. See `LICENSE` and `THIRD_PARTY.md`.
