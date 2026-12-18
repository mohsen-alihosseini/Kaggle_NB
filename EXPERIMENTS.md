# Experiments

CV = 5-fold × 3 repeated stratified CV on train (registry patients only), Harrell's C-index.
LB = public leaderboard (35% of test, both study types).

## Model / feature-set baselines (2 repeats)
| model | featset (ncols) | CV |
|---|---|---|
| Cox (sksurv, alpha=10) | core (161) | 0.610 |
| Coxnet | core (161) | 0.626 |
| RSF | core (161) | 0.612 |
| XGB survival:cox d3 | core (161) | 0.623 |
| Coxnet | all (365) | 0.616 |
| XGB survival:cox d3 | all (365) | 0.622 |
| rank-blend of all 10 | | 0.630 |

Sparse MedDRA/ATC detail columns (`all`) hurt; dropping them (`core`) helps.

## Curated feature set + recency features (3 repeats)
| model | CV |
|---|---|
| Coxnet l1=0.5 a=0.02 | 0.633 |
| Coxnet l1=0.9 a=0.02 | 0.635 |
| ridge Cox (numpy) l2=0.3 | 0.630 |
| XGB d1, 400 trees | 0.635–0.637 |
| RSF leaf 25 | 0.629 |
| 0.5·ridgeCox + 0.5·XGB d1 (rank) | 0.638 |

Strongest univariate signals: recency of prior systemic therapy (C≈0.60 among patients with records),
prior radiotherapy recency, METALOC4, number of prior regimens, age group (younger = higher risk),
systolic BP, QoL functional scores, ECOG.

## Submissions
| # | date | description | CV | public LB |
|---|---|---|---|---|
| 1 | 2026-12-18 | v1: curated feats, 0.5 ridgeCox + 0.5 XGB d1 (5 seeds) | 0.638 | pending |
