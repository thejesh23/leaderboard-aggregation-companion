# Departures from the analysis plan

`ANALYSIS_PLAN.md` was committed before any rule was scored on v1 or MTEB and is left unchanged. This file lists what differs from it, as of 2026-12-27.

## Planned and changed
1. **Transfer question.** The plan compares panel correlations with *realised regret*. The first draft reported the share of random regret removed instead. The paper
   now reports the planned statistic first and labels the other as post hoc.
2. **v2 scores.** The pilot used the leaderboard's chance-normalized columns. The study's v2 matrix holds raw scores, because it was rebuilt from the per-task result files to allow
   subtask analysis. The plan did not mention the change. The normalized version is now a sensitivity run (`scripts/extra.py`).
3. **Panel size in three sensitivity cells.** The 6-9 B cell and both panel-age cells use panels of 30, because fewer blocks are available. The 6-9 B cell also uses pools of 10.
4. **Counts of zero scores.** The plan gives 567 v1 models with GSM8K = 0. That count was taken before models no longer listed on the leaderboard were removed; 561 of the 6,758 listed models are dropped.
   **Zero rule on v2.** The rule on exact zeros also removes 120 v2 models, mostly for MATH. The plan mentioned only v1.

## Planned and reported only in this archive
5. The ablations on v2 (`results/ablations.csv`, suite `v2`), including the alternative lineage blocks (S2). The paper states only that TOPSIS is 0.29 points worse than the mean with these blocks.

## Added after the results were seen
6. `scripts/posthoc.py`: agreement of picks with the mean, implied family weights, sums of squares, the Copeland noise check.
7. `scripts/extra.py`, prompted by an internal review: paired intervals for subtask against family averaging and for min-max against vector normalization in TOPSIS; chance-normalized
   input; reversals per pair and between rank neighbours; drawn contests; reversals on the K-1 families used for selection; pools of models with at least 13 B parameters.
8. The parity argument for Copeland's rule (Fact 3).
9. `scripts/leading.py` and `scripts/top_pair.py`, prompted by an independent review of the finished draft: pools drawn from the leading quarter or half of each suite (filtered by the
   mean or by Borda of the visible families), rules computed once on the whole table, three reference points, and single-model removals from the whole table. The plan had ruled out pools chosen by
   score. The reviewer had probed the same question first and reported the direction of the v1 result, so this analysis is post hoc in the full sense. All of its settings are in
   `results/leading.json`; the paper tabulates the top quarter and describes the rest.

H1, H2, H3, the margin, the readings, the number of replicates and the Holm families are as planned.
