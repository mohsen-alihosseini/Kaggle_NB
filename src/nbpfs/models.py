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
    dom = [c for c in cols if c.startswith("D_")]
    cols = [c for c in cols if not c.startswith("D_")]   # existing sets stay as they were (v4)
    if featset == "dom_nocount":
        return [c for c in CURATED if c in cols and c not in COUNTS] + dom
    if featset == "domonly":
        return [c for c in CURATED if c in cols and c not in COUNTS and not ONTREAT_RE.match(c)
                and not c.startswith(("ECOG_", "VS_", "ECG_", "QS1_", "QS2_"))] + dom
    if featset == "noschedcore_dom":
        return [c for c in cols if not SCHED_RE.match(c) and not DETAIL_RE.match(c)
                and c not in COUNTS] + dom
    if featset == "core":
        cols = [c for c in cols if not DETAIL_RE.match(c)]
    elif featset == "curated":
        cols = [c for c in CURATED if c in cols]
    elif featset == "curated2":
        extra = [c for c in cols if re.match(r"^(ECOG_ECOG|VS_(SYSBP|WEIGHT|BMI)|QS1_SCORE\d|QS2_SCORE\d)_"
                                             r"(base|late|dlate|slope)$", c)]
        cols = [c for c in CURATED + extra + ["AEACNRIB1", "AEACNRIB2"] if c in cols and c != "AEACNRIB"]
    elif featset == "nosched":
        # everything except visit-schedule columns (protocol-driven in the trial)
        cols = [c for c in cols if not SCHED_RE.match(c) and c != "AEACNRIB"]
    elif featset == "curated_nocount":
        cols = [c for c in CURATED if c in cols and c not in COUNTS]
    elif featset == "noschedcore_nocount":
        cols = [c for c in cols if not SCHED_RE.match(c) and not DETAIL_RE.match(c)
                and c not in COUNTS]
    elif featset == "baseline_only":
        cols = [c for c in CURATED if c in cols and c not in COUNTS and not ONTREAT_RE.match(c)]
    elif featset == "minimal":
        cols = [c for c in MINIMAL if c in cols]
    elif featset == "noschedcore":
        cols = [c for c in cols if not SCHED_RE.match(c) and not DETAIL_RE.match(c) and c != "AEACNRIB"]
    return cols


SCHED_RE = re.compile(r"^(VS|ECOG|ECG|QS1|QS2)_(n|lastday)$")
# recording-sensitive counts (trials record AEs / conmeds / history far more completely)
COUNTS = ("SAECOUNT", "CTCCOUNT", "CMCOUNT", "MHCOUNT", "AEACNRIB", "AEACNRIB1", "AEACNRIB2")
# on-treatment summaries of the long tables (anything but the first/baseline value)
ONTREAT_RE = re.compile(r"^(VS|ECOG|ECG|QS1|QS2)_.*_(last|mean|min|max|delta|late|dlate|slope|pctchg)$"
                        r"|^VS_weight_pctchg$")
# established prognostic factors in HR+/HER2- advanced breast cancer
MINIMAL = (["AGEGROUP", "MENOSTAT", "n_metasites", "de_novo", "log_dx_yrs", "HISTGRAD_c",
            "RECSTATUS2", "THERAPY1", "ECOG_ECOG_first", "log_rec_med", "relapse_2y", "PM_n",
            "PM_n_prog"] + [f"METALOC{i}" for i in range(1, 7)])


# Clinically motivated, domain-robust feature subset (no visit-count / schedule features).
CURATED = (
    ["AGEGROUP", "MENOSTAT", "n_metasites", "de_novo", "log_dx_yrs", "STAGEBSL", "HISTGRAD_c",
     "LOC", "THERAPY1", "THERAPY2", "THERAPY3"]
    + [f"METALOC{i}" for i in range(1, 7)]
    + [f"RECSTATUS{i}" for i in range(1, 4)]
    + ["log_rec_med", "log_rec_rad", "log_rec_sur", "prior_within_1y", "PM_n", "PM_n_prog",
       "relapse_2y", "relapse_5y", "log_rec_endo", "PM_cls5_n",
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
                          thread_count=4, allow_writing_files=False)
    m.fit(Xtr, y)
    return m.predict(Xte)


def _cox_ridge_fit(A, e, t, l2, l1=0.0, eps=1e-4):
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
        if l1:
            sa = np.sqrt(beta * beta + eps)   # smooth |beta|
            loss += l1 * sa.sum()
            grad = grad + l1 * beta / sa
        return loss, grad

    res = minimize(f, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B")
    return res.x


def fit_predict_coxridge(Xtr, e, t, Xte, l2=0.05, l1=0.0):
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    A = np.clip(pipe.fit_transform(Xtr), -5, 5)
    B = np.clip(pipe.transform(Xte), -5, 5)
    beta = _cox_ridge_fit(A, np.asarray(e), np.asarray(t, float), l2, l1)
    return B @ beta


def fit_predict_coxen(Xtr, e, t, Xte, alpha=0.02, l1_ratio=0.9):
    """Elastic-net Cox (glmnet parametrisation), numpy/scipy only: replaces sksurv Coxnet on Kaggle."""
    return fit_predict_coxridge(Xtr, e, t, Xte, l2=alpha * (1 - l1_ratio), l1=alpha * l1_ratio)


class Prep:
    """Median impute + missing flags (>5% missing) + 1/99% clip + z-score."""
    def __init__(self, clip=True, flags=True):
        self.clip, self.flags = clip, flags

    def fit(self, X):
        X = X.astype(float)
        self.med = X.median()
        self.miss = [c for c in X.columns if X[c].isna().mean() > 0.05] if self.flags else []
        self.lo, self.hi = X.quantile(0.01), X.quantile(0.99)
        Z = self._z(X)
        self.mu, self.sd = Z.mean(), Z.std().replace(0, 1)
        return self

    def _z(self, X):
        Z = X.astype(float).fillna(self.med)
        if self.clip:
            Z = Z.clip(self.lo, self.hi, axis=1)
        return pd.concat([Z, X[self.miss].isna().astype(float).add_prefix("isna_")], axis=1)

    def transform(self, X):
        return ((self._z(X) - self.mu) / self.sd).fillna(0).values


def fit_predict_coxridge2(Xtr, e, t, Xte, l2=1.0, flags=True):
    pr = Prep(flags=flags).fit(Xtr)
    beta = _cox_ridge_fit(pr.transform(Xtr), np.asarray(e), np.asarray(t, float), l2)
    return pr.transform(Xte) @ beta


def martingale_target(t, e):
    t = np.asarray(t, float); e = np.asarray(e, float)
    ut = np.unique(t)
    d = np.array([e[t == u].sum() for u in ut])
    nrisk = np.array([(t >= u).sum() for u in ut])
    H = np.cumsum(d / nrisk)
    return e - H[np.searchsorted(ut, t)]


def fit_predict_etmart(Xtr, e, t, Xte, seed=0, n=500, leaf=20, mf=0.3):
    from sklearn.ensemble import ExtraTreesRegressor
    pr = Prep(clip=False).fit(Xtr)
    m = ExtraTreesRegressor(n_estimators=n, min_samples_leaf=leaf, max_features=mf, n_jobs=4,
                            random_state=seed).fit(pr.transform(Xtr), martingale_target(t, e))
    return m.predict(pr.transform(Xte))


def fit_predict_pairrank(Xtr, e, t, Xte, l2=0.75, flags=False):
    """Pairwise logistic ranking on comparable pairs (directly optimises a smooth Harrell's C)."""
    from scipy.optimize import minimize
    from scipy.special import expit
    pr = Prep(flags=flags).fit(Xtr)
    z = pr.transform(Xtr)
    t = np.asarray(t, float); e = np.asarray(e)
    ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    i, j = np.where(ok & (e[:, None] == 1))   # i progressed earlier than j -> want s_i > s_j
    n = len(t)

    def obj(w):
        sc = z @ w
        d = sc[j] - sc[i]
        g = expit(d) / len(i)
        grad = np.bincount(j, g, n) - np.bincount(i, g, n)
        return np.logaddexp(0, d).mean() + 0.5 * l2 * (w @ w), z.T @ grad + l2 * w

    w = minimize(obj, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x
    return pr.transform(Xte) @ w


def fit_predict_kpair(Xtr, e, t, Xte, g=0.3, l2=0.015, flags=False, kind="poly2"):
    """Kernel pairwise ranker: K = lin + g * lin^2 (squares and pairwise products), logistic loss over
    comparable pairs, RKHS penalty, solved in the dual by L-BFGS. Idea from caoyupeng's public notebook."""
    from scipy.optimize import minimize
    from scipy.special import expit
    pr = Prep(flags=flags).fit(Xtr)
    A, B = np.clip(pr.transform(Xtr), -4, 4), np.clip(pr.transform(Xte), -4, 4)
    p = A.shape[1]
    if kind == "poly2":
        gram = lambda U, V: (lambda L: L + g * L * L)(U @ V.T / p)
    elif kind == "rbf":
        gram = lambda U, V: np.exp(-g * ((U * U).sum(1)[:, None] + (V * V).sum(1)[None] - 2 * U @ V.T) / p)
    else:   # "add": one smooth curve per column plus the linear part
        gram = lambda U, V: (sum(np.exp(-g * (U[:, k, None] - V[None, :, k]) ** 2) for k in range(p)) + U @ V.T) / p
    K = gram(A, A)
    t = np.asarray(t, float); e = np.asarray(e)
    ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    i, j = np.where(ok & (e[:, None] == 1))
    n, m = len(t), len(i)

    def obj(a):
        s = K @ a
        d = s[j] - s[i]
        q = expit(d) / m
        ds = np.bincount(j, q, n) - np.bincount(i, q, n)
        return np.logaddexp(0, d).mean() + 0.5 * l2 * a @ s, K @ ds + l2 * s

    a = minimize(obj, np.zeros(n), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x
    return gram(B, A) @ a


MODELS = {
    "kpair": fit_predict_kpair,
    "coxen": fit_predict_coxen,
    "pairrank": fit_predict_pairrank,
    "coxridge2": fit_predict_coxridge2,
    "etmart": fit_predict_etmart,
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
