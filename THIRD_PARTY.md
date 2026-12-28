# Third-party material

The files in `data/` were built by `scripts/build_oll.py`, `scripts/build_mteb.py` and `scripts/build_normalized.py` from five public datasets. The scores, model names and
model metadata in them come from those sources and are **not** relicensed here. Checked on 2026-12-27:

| Source (Hugging Face dataset) | Revision | Used for | License stated by the source |
|---|---|---|---|
| open-llm-leaderboard-old/results | 23474373 | `data/v1_*` | none stated |
| open-llm-leaderboard-old/contents | 791ca1c8 | `data/v1_models.csv.gz`, checks | none stated |
| open-llm-leaderboard/results | aa81ecc3 | `data/v2_*` | none stated |
| open-llm-leaderboard/contents | 9c09a7ca | `data/v2_models.csv.gz`, checks | none stated |
| mteb/results | 7924dcbb | `data/mteb_*` | none on the dataset card; the project's repository of the same results, github.com/embeddings-benchmark/results, is under CC0 1.0 |

What was changed: scores were filtered to complete cases, averaged into benchmark families, and rescaled (`*_normalized`). No model output, prompt or benchmark question is included.
If you reuse the scores, credit the Open LLM Leaderboard and MTEB as well as this archive; `references.bib` has the entries (`openllmv1results`, `openllmv2results`, `mtebresults2026`).
