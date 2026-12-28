# Analysis plan (Idea 4004)

Fixed on 2026-12-27, before any aggregation rule was scored on the v1 or MTEB matrices.

**What had been seen.** The pilot (`pilot/`) scored the ten rules on the six v2 benchmarks, so every v2
result is **exploratory**. For v1 and MTEB only the marginal summaries printed by the build scripts
(means, ranges, zero counts, coverage) had been seen. v1 and MTEB are **confirmatory**.

## Data
| Suite | Source (revision) | Families held out in turn |
|---|---|---|
| v1 | open-llm-leaderboard-old/results (23474373) | ARC, HellaSwag, MMLU, TruthfulQA, Winogrande, GSM8K |
| MTEB | mteb/results (7924dcbb), task list MTEB(eng, v2) | Classification, Clustering, PairClassification, Reranking, Retrieval, STS, Summarization |
| v2 | open-llm-leaderboard/results (aa81ecc3) | IFEval, BBH, MATH, GPQA, MuSR, MMLU-Pro |

- Complete cases only. A family score follows the leaderboard's own definition (v1, v2) or is the mean
  of the family's tasks (MTEB).
- A model with an exact zero on any family is dropped from the primary analysis as a failed run
  (567 v1 models have GSM8K = 0). Sensitivity S1 keeps them.
- v2 rows flagged by the leaderboard are dropped. The v1 table marks every row as flagged, so it
  cannot be used as a filter there.
- v2 ARC exists for only 216 models and is not used.

## Units
- **Lineage block:** architecture x parameter count to 0.1 B (v1, v2); root of the declared
  `adapted_from` chain (MTEB). Sensitivity S2 uses the declared base-model root for v2 and the
  organisation for MTEB.
- **Pool:** 20 models from 20 different blocks, one model drawn at random in each block. Pools are never
  chosen by score.
- **Anchor panel:** 50 blocks (MTEB: 30), one model each, redrawn many times and never in a pool.

## Rules
Arithmetic mean (reference), geometric mean of score+1, z-score mean, Borda, Copeland, TOPSIS, EDAS, VIKOR
(v = 0.5), anchored z-score, anchored percentile. Equal weights. Controls outside the test family: a random pick,
and a first-principal-component score with loadings from the panel.

## Outcomes
- **Primary: selection regret** in points on the held-out family: best score in the pool minus the score of
  the rule's top model, averaged over tied top models; mean over held-out families with equal weight.
- **Reversal:** share of single-model removals that strictly flip at least one retained pair, on all
  families of the suite. Also the share where the winner changes although it was not removed, and the
  same two shares when a near-copy (N(0, 0.5) points per family) of a random member is added.
- Secondary: regret in units of the pool's standard deviation on the held-out family; Spearman correlation.

## Hypotheses and readings
Delta = regret(rule) - regret(mean). Practical margin: **1 point**, chosen as well below the 6-7 points
of regret in the pilot.
- **H1.** For each of the nine other rules, Delta differs from 0. Holm over nine, within suite.
- **H2.** Anchoring costs less than 1 point: regret(anchored z) - regret(z) and regret(anchored
  percentile) - regret(Borda) have interval upper ends below +1. Holm over two, within suite.
- **H3.** Each pool-relative rule (z, Borda, Copeland, TOPSIS, EDAS, VIKOR) reverses a pair in
  more than 5% of removals. Pointwise and anchored rules cannot reverse; that is a property, not a
  finding.

Every Delta gets exactly one reading from its 95% interval:
1. *materially better / worse*: the whole interval is beyond the margin;
2. *better / worse, not shown material*: excludes 0 but reaches inside the margin;
3. *equivalent*: contains 0 and lies inside (-1, +1);
4. *inconclusive*: anything else.

## Inference
Bootstrap, 1,000 replicates. Each resamples lineage blocks with replacement and redraws panels and pools.
**Interval A** keeps the benchmark families fixed and speaks about these benchmarks. **Interval B** also
resamples the held-out families and speaks about new ones; with six or seven families it is wide and
approximate. Readings use A for "on this suite" and B for any general claim. p-values are
two-sided from the bootstrap distribution of A.

## Ablations (descriptive, no tests)
Pool size 5/10/40; panel size 10/25/100 (v1, v2); aggregation over subtasks rather than families; unrestricted
pools (no block limit); pools within one size band (6-9 B); oldest-quarter versus newest-quarter panel scored on
newest-half pools (v1, v2). For the transfer question: within each suite, the panel correlation between each retained
family and the mean of the others, against realised regret on the held-out family.

Changes after this date are listed here with the reason.

### Amendments of 2026-12-27, made before any rule was scored on v1 or MTEB (after the literature review)
1. Four more controls outside the tests: geometric mean with shift 0.01, TOPSIS with min-max normalization, VIKOR with
   v = 0 and v = 1. Reason: these are free choices a reviewer would question. H1-H3 are unchanged.
2. Second reason for the 1-point margin: it is close to the sampling error of one family score on v1, where most families have
   about 800 to 1,300 items (`describe.py`).
3. `describe.py` reports near-copy frequency, family correlations and block sizes. It scores no rule.
