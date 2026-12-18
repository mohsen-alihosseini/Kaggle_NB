# Kaggle_NB — Novartis Breast Cancer Progression Prediction

Solution code for the Kaggle competition
[Novartis - Breast Cancer Progression Prediction](https://www.kaggle.com/competitions/novartis-breastcancer):
rank patients with advanced breast cancer on Ribociclib-based therapy by their risk of
earlier disease progression (progression-free survival), using only data up to treatment Day 99.

## The problem in one paragraph
Training data is 1,146 **real-world registry** patients (`STUDYTYPE=2`). The hidden test set
(~920 patients) also contains ~346 **clinical-trial** patients (`STUDYTYPE=1`) that never appear
in training. The score is the mean of Harrell's C-index computed separately inside each study type,
so half the score measures *out-of-domain generalisation*. Local CV can only estimate the registry
half; the trial half is only visible through the leaderboard.

## Approach (v1)
- **Features** (`src/nbpfs/features.py`): baseline clinical characteristics, summaries
  (first/last/mean/min/max/delta) of the longitudinal tables (vitals, ECOG, ECG, QoL), and
  treatment-history *recency* (how recently the patient had prior systemic therapy, radiotherapy,
  surgery). Recency of prior therapy (a proxy for endocrine resistance / line of therapy) and
  liver-like metastatic site are the strongest single signals.
- **Domain-robust feature selection**: drop columns constant in train (they become active only for
  trial patients), drop ECG intervals that are always missing in the trial, and use a curated set
  of 56 clinically motivated features instead of the ~400 sparse MedDRA/ATC count columns.
- **Models** (`src/nbpfs/models.py`): ridge-penalised Cox (pure numpy/scipy) + XGBoost
  `survival:cox` with depth-1 trees (additive, less prone to domain-specific interactions);
  rank-averaged.
- **Validation** (`scripts/cv.py`): 5-fold × 3 repeated stratified CV with the competition metric
  (`src/nbpfs/metric.py`).

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# accept the competition rules on Kaggle, then authenticate the CLI (`kaggle auth login`)
.venv/bin/kaggle competitions download -c novartis-breastcancer -p data && (cd data && unzip -o novartis-breastcancer.zip)
.venv/bin/python scripts/cv.py --models coxridge xgb --featsets curated   # local CV
.venv/bin/python scripts/build_kernel.py                                   # -> kernel/nb-pfs-submit.py
.venv/bin/kaggle kernels push -p kernel                                    # run on Kaggle (internet off)
```
`build_kernel.py` inlines the `src/` modules and `kernel/config.py` into one self-contained script,
because code-competition submissions run offline without this repo.

## Results
See [EXPERIMENTS.md](EXPERIMENTS.md).

Competition data is not included (it is subject to the competition rules).
