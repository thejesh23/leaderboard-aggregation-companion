# Data availability

All input scores are public: the result archives of the Open LLM Leaderboard and of MTEB. The companion archive supplied with this article holds the score matrices built from them (`data/`), the analysis plan with its dated amendments (`ANALYSIS_PLAN.md`), the study, test and table-generating code (`scripts/`), and the bootstrap and summary results (`results/`), including the per-family differences behind Fig. 2.

## Sources

No model was run for this study. All scores come from public result archives, read at fixed revisions:

| Suite | Hugging Face dataset | Revision |
|---|---|---|
| Open LLM Leaderboard v1 | open-llm-leaderboard-old/results | 23474373 |
| Open LLM Leaderboard v2 | open-llm-leaderboard/results | aa81ecc3 |
| v1 / v2 published tables (model metadata, checks) | open-llm-leaderboard-old/contents, open-llm-leaderboard/contents | 791ca1c8, 9c09a7ca |
| MTEB | mteb/results | 7924dcbb |

The score matrices built from them are in `data/`. The upstream archives keep their own terms; see `THIRD_PARTY.md`. The 3,000 raw bootstrap
cells are not shipped; `results/boot_*.npz` holds the panel means that the analysis uses, and `scripts/study.py` regenerates the cells
in about a minute on 16 cores.
