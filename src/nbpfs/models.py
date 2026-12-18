"""Survival models that each return a risk score (higher = earlier progression).

Pure-library imports only: inlined into the Kaggle script by scripts/build_kernel.py.
"""
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DETAIL_RE = re.compile(r"^(SAESOC|SAEHLG|CTCSOC|CTCHLG|MHSOC|MHHLG|CMATC)_\d+$")


def select_columns(X: pd.DataFrame, train_X: pd.DataFrame, featset: str):
    """Pick feature columns using train only (columns constant in train are dropped)."""
    cols = [c for c in train_X.columns if train_X[c].nunique(dropna=True) > 1]
    cols = [c for c in cols if c not in ("STUDYTYPE",)]
    if featset == "core":
        cols = [c for c in cols if not DETAIL_RE.match(c)]
    elif featset == "curated":
        cols = [c for c in CURATED if c in cols]
    return cols


# Clinically motivated, domain-robust feature subset (no visit-count / schedule features).
CURATED = (
    ["AGEGROUP", "MENOSTAT", "n_metasites", "de_novo", "log_dx_yrs", "STAGEBSL", "HISTGRAD_c",
     "LOC", "THERAPY1", "THERAPY2", "THERAPY3"]
    + [f"METALOC{i}" for i in range(1, 7)]
    + [f"RECSTATUS{i}" for i in range(1, 4)]
    + ["log_rec_med", "log_rec_rad", "log_rec_sur", "prior_within_1y", "PM_n", "PM_n_prog",
       "PM_best_resp", "PM_any_PD", "RAD_n", "SUR_n"]
    + ["ECOG_ECOG_first", "ECOG_ECOG_last", "ECOG_ECOG_max"]
    + ["VS_SYSBP_mean", "VS_DIABP_mean", "VS_HRTRATE_mean", "VS_BMI_first", "VS_weight_pctchg"]
    + ["ECG_RRINTERV_mean", "ECG_QTCFTIME_mean", "ECG_EGHEARTRAT_mean"]
    + ["QS1_SCORE1_first", "QS1_SCORE2_first", "QS1_SCORE3_first",
       "QS1_SCORE1_last", "QS1_SCORE2_last", "QS1_SCORE3_last",
       "QS2_SCORE4_first", "QS2_SCORE5_first", "QS2_SCORE4_last", "QS2_SCORE5_last"]
    + ["SAECOUNT", "CTCCOUNT", "CMCOUNT", "MHCOUNT", "AEACNRIB"]
)


def sksurv_y(event, time):
    from sksurv.util import Surv
    return Surv.from_arrays(event=np.asarray(event).astype(bool), time=np.asarray(time, float))


# ------------------------------------------------------------------ models
def fit_predict_cox(Xtr, e, t, Xte, alpha=10.0, l1_ratio=0.0):
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=False), StandardScaler())
    A = pipe.fit_transform(Xtr)
    B = pipe.transform(Xte)
    A, B = np.clip(A, -5, 5), np.clip(B, -5, 5)
    m = CoxPHSurvivalAnalysis(alpha=alpha, ties="efron")
    m.fit(A, sksurv_y(e, t))
    return m.predict(B)


def fit_predict_coxnet(Xtr, e, t, Xte, l1_ratio=0.5, alpha=0.02):
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    A = np.clip(pipe.fit_transform(Xtr), -5, 5)
    B = np.clip(pipe.transform(Xte), -5, 5)
    m = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, alphas=[alpha], max_iter=100000)
    m.fit(A, sksurv_y(e, t))
    return m.predict(B)


def fit_predict_rsf(Xtr, e, t, Xte, seed=0, n_estimators=500, min_samples_leaf=15,
                    max_features="sqrt"):
    from sksurv.ensemble import RandomSurvivalForest
    imp = SimpleImputer(strategy="median")
    A = imp.fit_transform(Xtr)
    B = imp.transform(Xte)
    m = RandomSurvivalForest(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                             max_features=max_features, n_jobs=-1, random_state=seed)
    m.fit(A, sksurv_y(e, t))
    return m.predict(B)


def fit_predict_xgb_cox(Xtr, e, t, Xte, seed=0, n_estimators=300, lr=0.02, max_depth=3):
    import xgboost as xgb
    y = np.where(np.asarray(e) == 1, np.asarray(t, float), -np.asarray(t, float))
    m = xgb.XGBRegressor(objective="survival:cox", n_estimators=n_estimators, learning_rate=lr,
                         max_depth=max_depth, subsample=0.8, colsample_bytree=0.5,
                         min_child_weight=5, reg_lambda=5.0, random_state=seed, n_jobs=4,
                         tree_method="hist")
    m.fit(Xtr, y)
    return m.predict(Xte, output_margin=True)


def fit_predict_cat_cox(Xtr, e, t, Xte, seed=0, iterations=600, lr=0.03, depth=4):
    from catboost import CatBoostRegressor
    t = np.asarray(t, float)
    y = np.where(np.asarray(e) == 1, t, -t)
    m = CatBoostRegressor(loss_function="Cox", iterations=iterations, learning_rate=lr,
                          depth=depth, l2_leaf_reg=5, random_seed=seed, verbose=0,
                          thread_count=4)
    m.fit(Xtr, y)
    return m.predict(Xte)


def _cox_ridge_fit(A, e, t, l2):
    """Ridge-penalised Cox (Breslow ties) by L-BFGS; numpy/scipy only."""
    from scipy.optimize import minimize
    order = np.argsort(-t, kind="mergesort")  # descending time -> cumulative risk sets
    A, e, t = A[order], e[order].astype(float), t[order]
    # index of last row with time >= t_i (handles ties: risk set includes all tied)
    _, first_idx = np.unique(-t, return_index=True)
    grp_end = np.empty(len(t), dtype=int)
    starts = np.sort(first_idx)
    ends = np.append(starts[1:], len(t)) - 1
    for s, en in zip(starts, ends):
        grp_end[s:en + 1] = en
    n = len(t)

    def f(beta):
        eta = A @ beta
        m = eta.max()
        w = np.exp(eta - m)
        cw = np.cumsum(w)[grp_end]
        cwx = np.cumsum(w[:, None] * A, axis=0)[grp_end]
        loss = -(e * (eta - m - np.log(cw))).sum() / n + 0.5 * l2 * beta @ beta
        grad = -(e[:, None] * (A - cwx / cw[:, None])).sum(0) / n + l2 * beta
        return loss, grad

    res = minimize(f, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B")
    return res.x


def fit_predict_coxridge(Xtr, e, t, Xte, l2=0.05):
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    A = np.clip(pipe.fit_transform(Xtr), -5, 5)
    B = np.clip(pipe.transform(Xte), -5, 5)
    beta = _cox_ridge_fit(A, np.asarray(e), np.asarray(t, float), l2)
    return B @ beta


MODELS = {
    "coxridge": fit_predict_coxridge,
    "cox": fit_predict_cox,
    "coxnet": fit_predict_coxnet,
    "rsf": fit_predict_rsf,
    "xgb": fit_predict_xgb_cox,
    "cat": fit_predict_cat_cox,
}


def rank01(x):
    x = np.asarray(x, float)
    return (rankdata(x) - 1) / max(len(x) - 1, 1)
