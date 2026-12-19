"""Generate the public write-up notebook from the repo sources.

usage: .venv/bin/python notebooks/build_public_nb.py
  -> notebooks/public/novartis-trial-robust-survival-ranking.ipynb (+ kernel-metadata.json, private)
"""
import ast
import json
import os
import re

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "novartis-trial-robust-survival-ranking"
OUT = os.path.join(ROOT, "notebooks", "public")

# functions in models.py that need scikit-survival / are not used here
DROP = {"sksurv_y", "fit_predict_cox", "fit_predict_coxnet", "fit_predict_rsf", "fit_predict_cat_cox",
        "fit_predict_coxridge2"}


def module_source(path, drop=()):
    src = open(os.path.join(ROOT, path)).read()
    tree = ast.parse(src)
    lines = src.splitlines()
    keep = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) \
                and node is tree.body[0]:
            continue  # module docstring
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue  # imports go in the setup cell
        if getattr(node, "name", None) in drop:
            continue
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "MODELS" for t in node.targets):
            continue
        start = (node.decorator_list[0].lineno if getattr(node, "decorator_list", None) else node.lineno) - 1
        keep.append("\n".join(lines[start:node.end_lineno]))
    return "\n\n\n".join(keep)


md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells += [md("""# Day-99 progression ranking: a trial-robust baseline (no scikit-survival needed)

Training holds **only registry patients**; half of the score comes from **clinical-trial patients we never see**.
This notebook is a compact, fully offline pipeline built around that fact:

* **Exact metric** — domain-stratified Harrell's C in numpy (`lifelines` and `scikit-survival` are **not installed**
  in the Kaggle image, so everything here is numpy / scipy / scikit-learn / xgboost).
* **Where the signal is** — how recently the patient had prior systemic therapy dominates; most of the signal
  sits in baseline facts, not in Day 0–99 trends.
* **Four model families, five members** — elastic-net Cox (numpy re-implementation of Coxnet), pairwise ranking logistic,
  depth-1 XGBoost Cox, martingale-residual ExtraTrees.
* **Leaderboard probes** — one-change submissions show that adverse-event / con-med / history counts hurt on
  trial patients, something registry CV cannot see.
* **A blending lesson** — greedily tuned blend weights *overfit*; equal weights win on held-out patients.

Code: [github.com/mohsen-alihosseini/Kaggle_NB](https://github.com/mohsen-alihosseini/Kaggle_NB)"""),
          md("## 1. Setup"),
          code("""N_REPEATS = 2      # repeats of 5-fold CV (more = tighter error bars, slower)
import glob, os, re, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold
warnings.filterwarnings("ignore")

for m in ("sklearn", "xgboost", "lifelines", "sksurv"):
    try:
        print(f"{m:10s}", __import__(m).__version__)
    except ImportError:
        print(f"{m:10s} not installed")

# chart style: recessive axes and grid, fixed categorical order
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b8b8b8",
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "figure.dpi": 110})"""),
          md("## 2. Data, features, models and the exact metric\n\nThe two library cells below are the repo's "
             "`features.py` and `models.py`. The test files are read at run time: the 6 placeholder rows "
             "become the ~920 hidden patients when the notebook is re-run for scoring."),
          code(module_source("src/nbpfs/features.py")),
          code(module_source("src/nbpfs/models.py", DROP)),
          code("""def find_data_dir():
    for p in glob.glob("/kaggle/input/**/train.csv", recursive=True):
        if os.path.exists(os.path.join(os.path.dirname(p), "test.csv")):
            return os.path.dirname(p)
    return os.environ.get("NB_DATA_DIR", "data")

DATA = find_data_dir()
train, tabs = load_split(DATA, "train")
test, test_tabs = load_split(DATA, "test")
T, E = train.PROGRESSDAY.values.astype(float), train.PROGRESS.values.astype(int)
print("train", train.shape, "| test", test.shape, "| event rate", E.mean().round(3))"""),
          code('''def cindex(time_, event, risk):
    """Harrell's C, identical to lifelines.utils.concordance_index(time, -risk, event).
    Permissible pair: T_i < T_j with E_i = 1, or T_i == T_j with E_i = 1 and E_j = 0."""
    t = np.asarray(time_, float); e = np.asarray(event, bool); r = np.asarray(risk, float)
    num = den = 0.0
    ti, ri = t[e], r[e]
    for s in range(0, len(ti), 512):
        a, b = ti[s:s + 512, None], ri[s:s + 512, None]
        perm = (a < t[None]) | ((a == t[None]) & ~e[None])
        den += perm.sum()
        num += ((b > r[None]) & perm).sum() + 0.5 * ((b == r[None]) & perm).sum()
    return num / den if den else 0.5


def competition_score(time_, event, risk, studytype):
    """Mean of Harrell's C computed separately inside each STUDYTYPE."""
    st = np.asarray(studytype)
    return float(np.mean([cindex(np.asarray(time_)[st == s], np.asarray(event)[st == s],
                                 np.asarray(risk)[st == s]) for s in np.unique(st)]))

try:
    from lifelines.utils import concordance_index
    rng = np.random.default_rng(0)
    tq, eq, rq = rng.integers(100, 400, 800), rng.integers(0, 2, 800), rng.integers(0, 30, 800)
    assert abs(cindex(tq, eq, rq) - concordance_index(tq, -rq, eq)) < 1e-12
    print("matches lifelines exactly")
except ImportError:
    print("lifelines not available here; the implementation follows the metric definition")'''),
          md("""## 3. The shift we cannot see

Every training patient is `STUDYTYPE = 2` (registry). About 346 hidden test patients are `STUDYTYPE = 1` (trial).
Columns that never vary in training carry no learnable signal, even though the data description says some of
them switch on in the trial. The ECG intervals `QRSINTERV` / `PRINTERV` are always missing in the trial, and
visit counts follow a fixed protocol schedule there — so this pipeline uses none of them."""),
          code("""const = [c for c in train.columns if train[c].nunique(dropna=False) <= 1]
print(len(const), "columns are constant in train, e.g.", const[:8], "...")
miss = {t: f"{d.USUBJID.nunique() / len(train):.0%}" for t, d in tabs.items()}
print("share of registry patients with any record per long table:", miss)"""),
          md("""## 4. Where the signal is

Prior therapy recency is the strongest single signal: patients whose last prior systemic therapy ended within
two years of baseline progress much sooner. Clinically this is a proxy for endocrine resistance / line of therapy,
which is exactly the kind of factor that should transfer from a registry to a trial."""),
          code("""X = build_features(train, tabs)
X_test = build_features(test, test_tabs).reindex(columns=X.columns)
assert (X.index == train.USUBJID).all()
print("feature table", X.shape)


def kaplan_meier(t, e):
    t, e = np.asarray(t, float), np.asarray(e, int)
    ut = np.unique(t[e == 1])
    s, S = 1.0, []
    for u in ut:
        s *= 1 - ((t == u) & (e == 1)).sum() / (t >= u).sum()
        S.append(s)
    return np.r_[99, ut], np.r_[1.0, S]


grp = np.select([X.rec_med.values <= -19999, X.rec_med.values < -730], ["no prior systemic therapy recorded",
                 "prior therapy ended > 2 years before"], "prior therapy ended ≤ 2 years before")
fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
for name, col in zip(["no prior systemic therapy recorded", "prior therapy ended > 2 years before",
                      "prior therapy ended ≤ 2 years before"], [BLUE, ORANGE, AQUA]):
    m = grp == name
    x, y = kaplan_meier(T[m], E[m])
    ax.step(x, y, where="post", color=col, lw=2, label=f"{name} (n={m.sum()})")
ax.set(xlabel="days from treatment start", ylabel="progression-free", ylim=(0, 1.02),
       title="Progression-free survival from the Day-99 landmark, by prior-therapy recency")
ax.legend(loc="upper right")
plt.show()"""),
          code("""rows = []
for c in select_columns(X, X, "curated"):
    v = X[c]; m = v.notna().values
    if v[m].nunique() < 2 or m.mean() < 0.5:
        continue
    ci = cindex(T[m], E[m], v[m])
    rows.append((c, max(ci, 1 - ci), "higher = riskier" if ci >= 0.5 else "lower = riskier"))
uni = pd.DataFrame(rows, columns=["feature", "C", "direction"]).sort_values("C").tail(15)
fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
ax.barh(uni.feature, uni.C - 0.5, left=0.5, color=BLUE, height=0.6)
for y, (c, d) in enumerate(zip(uni.C, uni.direction)):
    ax.text(c + 0.002, y, f"{c:.3f}  ({d})", va="center", fontsize=9, color=INK2)
ax.set(xlim=(0.5, 0.64), xlabel="univariate Harrell's C (oriented)",
       title="Top single features among the 60 curated ones: each is weak alone")
ax.grid(axis="y", visible=False)
plt.show()"""),
          md("""The best single feature reaches C ≈ 0.60 and most sit at 0.53–0.57. The signal is thin and spread out, so the
model must combine many weak, clinically sensible factors — and stay simple enough to survive the domain shift.

## 5. Models

All members return a risk score (higher = earlier progression) and are rank-averaged:

| member | why it is here |
|---|---|
| `coxen` | elastic-net Cox (smooth-L1 + L-BFGS in numpy). Reproduces scikit-survival's Coxnet CV exactly, but runs offline |
| `pairrank` | logistic loss on comparable pairs: a smooth surrogate of Harrell's C itself |
| `xgb` | XGBoost `survival:cox` with **depth-1** trees: an additive model, no domain-specific interactions |
| `etmart` | ExtraTrees regressing the martingale residual `E − H₀(T)`: turns any regressor into a survival ranker |

Feature sets: `curated_nocount` = ~55 clinically motivated features; `noschedcore_nocount` = everything except
visit-schedule columns and the sparse MedDRA/ATC blocks (the elastic net selects from it). Both leave out the
adverse-event / con-med / medical-history **counts** — section 7 shows why. The model code is in the library
cells of section 2."""),
          md("""## 6. Validation: repeated CV, and a trial-like subset

We cannot validate on trial patients. The closest we can get is the 681 registry patients with vitals, ECOG, ECG
and QoL records — trial-like completeness. Each member is scored on all patients and on that subset
(5-fold CV, repeated)."""),
          code("""MEMBERS = {
    "EN-Cox (curated)": ("coxen", "curated_nocount", dict(alpha=0.03, l1_ratio=0.9)),
    "EN-Cox (broad)": ("coxen", "noschedcore_nocount", dict(alpha=0.04, l1_ratio=0.9)),
    "pairwise rank": ("pairrank", "curated_nocount", dict(l2=0.75)),
    "XGB Cox depth 1": ("xgb", "curated_nocount", dict(max_depth=1, n_estimators=400)),
    "martingale ET": ("etmart", "curated_nocount", dict(leaf=15, mf=0.3)),
}
FN = {"coxen": fit_predict_coxen, "pairrank": fit_predict_pairrank, "xgb": fit_predict_xgb_cox,
      "etmart": fit_predict_etmart}
trial_like = X[["VS_n", "ECOG_n", "ECG_n", "QS1_n"]].notna().all(axis=1).values
folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=7).split(X, E))
OOF = {}
for name, (fn, fs, kw) in MEMBERS.items():
    cols = select_columns(X, X, fs)
    o = np.zeros((N_REPEATS, len(E)))
    t0 = time.time()
    for k, (tr, va) in enumerate(folds):
        o[k // 5, va] = FN[fn](X.iloc[tr][cols], E[tr], T[tr], X.iloc[va][cols], **kw)
    OOF[name] = np.array([rank01(r) for r in o])
    print(f"{name:18s} {len(cols):4d} cols  C={np.mean([cindex(T, E, r) for r in o]):.4f}  ({time.time() - t0:.0f}s)")"""),
          code("""def tl_c(P):
    return np.mean([cindex(T[trial_like], E[trial_like], r[trial_like]) for r in P])

res = pd.DataFrame({n: {"CV (all registry)": np.mean([cindex(T, E, r) for r in OOF[n]]),
                        "trial-like subset": tl_c(OOF[n])} for n in MEMBERS}).T
blend = np.mean(list(OOF.values()), axis=0)
res.loc["equal-weight blend"] = [np.mean([cindex(T, E, r) for r in blend]), tl_c(blend)]
res = res.sort_values("CV (all registry)")
fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
y = np.arange(len(res))
ax.hlines(y, res.min(axis=1), res.max(axis=1), color=GRID, lw=2)
for col, c, mk in zip(res.columns, [BLUE, ORANGE], ["o", "s"]):
    ax.plot(res[col], y, mk, ms=8, color=c, mec="white", mew=1.5, label=col)
ax.set_yticks(y, res.index); ax.grid(axis="y", visible=False)
ax.set(xlabel="Harrell's C", title="Every member ranks the trial-like subset at least as well as the full registry")
ax.legend(loc="lower right")
plt.show()
res.round(4)"""),
          md("""The trial-like patients are, if anything, easier to rank. But registry CV is blind to the real question —
does the ranking transfer to trial patients, whose data is *recorded* differently?

## 7. What the leaderboard said that CV could not

Before this notebook I ran one-change variants of the model as submissions. The public leaderboard covers about
320 patients from both studies, so `2 × LB − registry CV` is a rough read of the trial half (it shows two
decimals: treat ±0.01–0.02 as noise).

| variant | registry CV | public LB | implied trial half |
|---|---|---|---|
| 5 families, with AE / con-med / history counts | 0.641 | 0.69 | ≈ 0.74 |
| **same, counts removed** (this notebook) | 0.640 | **0.70** | **≈ 0.76** |
| linear members only | 0.639 | 0.69 | ≈ 0.74 |
| 19 textbook prognostic factors only | 0.634 | 0.67 | ≈ 0.71 |

Two readings. Counts of adverse events, con-meds and medical history are recorded far more completely in a trial,
so a model that learned "more recorded events → riskier" in the registry misranks trial patients; removing them
costs nothing on the registry. And going too lean hurts: the broader clinical picture does transfer. An earlier
simulation (adding Poisson noise to the counts) had said the counts were harmless — the shift is about *who* gets
more events recorded, not random noise, which is why the leaderboard was needed.

## 8. Blending: why not tune the weights?

A greedy (Caruana) search picks weights on out-of-fold predictions — but those predictions are the same patients
we score on. Below, weights are chosen on one half of the patients and scored on the other half."""),
          code("""def greedy(members, idx, steps=20):
    cnt, cur = {}, None
    for _ in range(steps):
        k = sum(cnt.values())
        best = max(((np.mean([cindex(T[idx], E[idx], r[idx]) for r in (members[n] if cur is None
                     else (cur * k + members[n]) / (k + 1))]), n) for n in members))
        cnt[best[1]] = cnt.get(best[1], 0) + 1
        cur = members[best[1]] if cur is None else (cur * k + members[best[1]]) / (k + 1)
    return cnt

rng = np.random.default_rng(0)
tuned, equal = [], []
for _ in range(3):
    perm = rng.permutation(len(E)); A, B = perm[:len(E) // 2], perm[len(E) // 2:]
    for fit, ev in ((A, B), (B, A)):
        w = greedy(OOF, fit)
        P = sum(OOF[n] * c for n, c in w.items()) / sum(w.values())
        tuned.append(np.mean([cindex(T[ev], E[ev], r[ev]) for r in P]))
        equal.append(np.mean([cindex(T[ev], E[ev], r[ev]) for r in blend]))
pd.DataFrame({"held-out C": [np.mean(tuned), np.mean(equal)]}, index=["greedy-tuned weights", "equal weights"]).round(4)"""),
          md("""With ~1,100 patients and a C around 0.64, weight tuning fits noise. Equal weights over a few diverse, individually
sound families are the more honest choice — and the safer one for the unseen trial half.

## 9. Fit on all patients and submit

Each member is refit on all 1,146 patients; ranks are averaged. Ranking inside each `STUDYTYPE` changes nothing
for the metric (it is computed per study) but keeps the file easy to blend."""),
          code("""SEEDS = {"xgb": [0, 1, 2, 3, 4], "etmart": [0, 1, 2]}
pred = np.zeros(len(X_test))
for name, (fn, fs, kw) in MEMBERS.items():
    cols = select_columns(X, X, fs)
    ps = [FN[fn](X[cols], E, T, X_test[cols], **(dict(kw, seed=s) if fn in SEEDS else kw))
          for s in SEEDS.get(fn, [None])]
    pred += rank01(np.mean([rank01(p) for p in ps], axis=0)) / len(MEMBERS)

sub = pd.DataFrame({"USUBJID": X_test.index, "prediction": pred})
sub = test[["USUBJID", "STUDYTYPE"]].merge(sub, on="USUBJID", how="left")
sub["prediction"] = sub.groupby("STUDYTYPE")["prediction"].transform(lambda s: rank01(s.fillna(s.median())))
sub = sub[["USUBJID", "prediction"]]
assert sub.USUBJID.is_unique and len(sub) == len(test) and np.isfinite(sub.prediction).all()
sub.to_csv("submission.csv", index=False)
sub.head()"""),
          md("""## 10. Takeaways

* **What helped:** prior-therapy recency and endocrine-resistance proxies (relapse within 2 / 5 years of prior
  therapy, not de novo); a curated feature set instead of ~400 sparse MedDRA / ATC columns; equal-weight rank
  blending of linear, pairwise and additive-tree models; dropping recording-sensitive counts (LB 0.69 → 0.70).
* **What did not:** CatBoost Cox (C ≈ 0.60 here), the sparse adverse-event / history / con-med blocks, deeper trees,
  tuned blend weights, visit-count features (protocol-driven in a trial).
* **Surprise:** dropping every Day 0–99 trend and keeping baseline facts costs only ≈ 0.005 C on the registry folds.

If this was useful, an upvote helps — and comments with ideas for bridging the registry → trial gap are very welcome.""")]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                  "language": "python"}})
os.makedirs(OUT, exist_ok=True)
path = os.path.join(OUT, f"{SLUG}.ipynb")
nbf.write(nb, path)
meta = {"id": f"mohsenavr/{SLUG}", "title": "Novartis Trial-Robust Survival Ranking",
        "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_internet": False, "dataset_sources": [],
        "competition_sources": ["novartis-breastcancer"], "kernel_sources": []}
json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w"), indent=2)
print("wrote", path)
