# Kaliden Aiarys, "Novartis | LB 0.71 | Clinical Cox + Domain Ranks"
# https://www.kaggle.com/code/kalidenaiarys/novartis-lb-0-71-clinical-cox-domain-ranks
# Kaggle notebook, released under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Changes: code cells joined into one script; the EDA figure cells and the CV comparison cells that only
# print tables were left out (only their `folds` line is kept). Models, features, seeds, weights and the model-selection step are unchanged.
N_REPEATS = 3          # repeats of 5-fold CV; 3 keeps the rerun short, 10 tightens the error bars
SEED = 2026
import os, sys, time, glob, math, json, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
LEDGER = []            # rows of the micro-optimisations and contraptions table, filled as we go
def ledger(name, replaces, before, after, why):
    LEDGER.append({"trick": name, "replaces": replaces, "before": before, "after": after, "why": why})
for m in ("sklearn", "xgboost", "lightgbm", "catboost", "lifelines", "sksurv", "torch"):
    try:
        print(f"{m:10s}", __import__(m).__version__)
    except Exception as e:
        print(f"{m:10s} missing")

"""Data loader. Finds the competition folder on Kaggle or locally and reads every table dynamically."""
import os, glob, time, json, math, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]


def find_root():
    """Return the folder holding train.csv, test.csv, train/ and test/."""
    cands = [os.environ.get("NBC_DATA", "")]
    cands += [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "train.csv")) and os.path.exists(os.path.join(c, "test.csv")):
            return os.path.abspath(c)
    raise FileNotFoundError("competition data not found")


def load_split(root, split):
    """Patient table plus a dict of long tables for split 'train' or 'test'. Missing tables become empty frames."""
    base = pd.read_csv(os.path.join(root, f"{split}.csv"))
    tabs = {}
    for t in TABLES:
        p = os.path.join(root, split, f"{t}.csv")
        tabs[t] = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame({"USUBJID": []})
    return base, tabs

ROOT = find_root()
train, tabs = load_split(ROOT, "train")
test, test_tabs = load_split(ROOT, "test")
print(ROOT, "| train", train.shape, "| test", test.shape, "| test STUDYTYPE", test.STUDYTYPE.value_counts().to_dict())
print({t: len(d) for t, d in tabs.items()})

def cindex(time_, event, risk):
    """Harrell's C exactly as lifelines.utils.concordance_index(time, -risk, event).

    Permissible pair (i, j): T_i < T_j with E_i = 1, or T_i = T_j with E_i = 1 and E_j = 0.
    A pair scores 1 if risk_i > risk_j, 0.5 on a tie. Vectorised O(n^2) in blocks; n ~ 1e3 takes ~5 ms."""
    t = np.asarray(time_, float); e = np.asarray(event, bool); r = np.asarray(risk, float)
    ti, ri = t[e], r[e]
    num = 0.0; den = 0.0
    for s in range(0, len(ti), 512):
        a, b = ti[s:s + 512, None], ri[s:s + 512, None]
        perm = (a < t[None, :]) | ((a == t[None, :]) & ~e[None, :])
        den += perm.sum()
        num += ((b > r[None, :]) & perm).sum() + 0.5 * ((b == r[None, :]) & perm).sum()
    return num / den if den else 0.5


def stratified_score(df_true, pred):
    """Competition score: mean of C within each STUDYTYPE present."""
    out = []
    for s, g in df_true.groupby("STUDYTYPE"):
        out.append(cindex(g.PROGRESSDAY.values, g.PROGRESS.values, pred[g.index.values]))
    return float(np.mean(out))

DAYCOL = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}
LONG_VARS = {
    "VS": ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI"],
    "ECOG": ["ECOG"],
    "ECG": ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT", "QTINTERCAT"],
    "QS1": ["SCORE1", "SCORE2", "SCORE3"],
    "QS2": ["SCORE4", "SCORE5"],
}
SPARSE_PREFIX = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
RECORDING_COLS = ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT") + SPARSE_PREFIX


def _long_summary(df, idcol, dcol, vcols, prefix):
    """Per patient summaries of a long table in one vectorised pass: first, last, min, max, mean, n,
    OLS slope per 30 days, baseline (nearest to day 0 within days <= 14), late (last value in days 56..99),
    late minus baseline. Slope comes from grouped sums, no Python loop over patients."""
    out = []
    df = df.sort_values([idcol, dcol])
    for v in vcols:
        d = df[[idcol, dcol, v]].dropna()
        if d.empty:
            continue
        g = d.groupby(idcol)
        x, y = d[dcol].astype(float), d[v].astype(float)
        s = pd.DataFrame({idcol: d[idcol], "x": x, "y": y, "xx": x * x, "xy": x * y})
        S = s.groupby(idcol).agg(n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"), sxx=("xx", "sum"), sxy=("xy", "sum"))
        den = S.n * S.sxx - S.sx ** 2
        slope = np.where(den > 1e-9, (S.n * S.sxy - S.sx * S.sy) / den.replace(0, np.nan), np.nan) * 30.0
        r = pd.DataFrame({f"{prefix}{v}_first": g[v].first(), f"{prefix}{v}_last": g[v].last(),
                          f"{prefix}{v}_min": g[v].min(), f"{prefix}{v}_max": g[v].max(),
                          f"{prefix}{v}_mean": g[v].mean(), f"{prefix}{v}_slope": pd.Series(slope, index=S.index)})
        early = d[d[dcol] <= 14].assign(k=lambda z: np.where(z[dcol] <= 0, -z[dcol], 1000 + z[dcol]))
        base = early.sort_values([idcol, "k"]).groupby(idcol)[v].first()
        late = d[d[dcol] >= 56].groupby(idcol)[v].last()
        r[f"{prefix}{v}_base"] = base
        r[f"{prefix}{v}_late"] = late
        r[f"{prefix}{v}_dlate"] = late - base
        out.append(r)
    return pd.concat(out, axis=1) if out else pd.DataFrame()


def build_features(base, tabs):
    """Patient-level feature table, indexed like `base`. Columns are grouped by name prefix:
    p_ (patient table), v_/e_/g_/q_ (vitals, ECOG, ECG, QoL), m_/r_/s_ (prior meds, radiation, surgery),
    n_ (schedule: visit counts and has-table flags; protocol sensitive), and the raw recording blocks."""
    ids = base.USUBJID
    F = pd.DataFrame(index=ids.values)
    b = base.set_index("USUBJID")
    # patient table
    F["p_age"] = b.AGEGROUP
    F["p_meno"] = b.MENOSTAT
    F["p_eth_cauc"] = (b.ETHNIC == 1).astype(float)
    F["p_stageinit"] = b.STAGEINIT
    F["p_denovo"] = (b.STAGEINIT == 8).astype(float).where(b.STAGEINIT.notna())
    F["p_stagebsl"] = b.STAGEBSL
    F["p_dx_days"] = -b.STAGEINITDAY
    F["p_logdx"] = np.log1p(np.clip(-b.STAGEINITDAY, 0, None))
    F["p_meta"] = b.META
    F["p_loc"] = b.LOC
    for k in range(1, 7):
        F[f"p_metaloc{k}"] = b[f"METALOC{k}"]
    F["p_nmeta"] = b[[f"METALOC{k}" for k in range(1, 7)]].sum(axis=1, min_count=1)
    for k in range(1, 4):
        F[f"p_rec{k}"] = b[f"RECSTATUS{k}"]
    F["p_grade"] = b.HISTGRAD.where(b.HISTGRAD != 99)
    F["p_ae_rib1"] = (b.AEACNRIB == 1).astype(float)
    F["p_ae_rib2"] = (b.AEACNRIB == 2).astype(float)
    for k in range(1, 6):
        F[f"p_ther{k}"] = b[f"THERAPY{k}"]
    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        F[c] = b[c]
    sparse = [c for c in b.columns if c.startswith(SPARSE_PREFIX)]
    F[sparse] = b[sparse].fillna(0).values
    # vitals
    vs = tabs["VS"].copy()
    if len(vs):
        h = vs.groupby("USUBJID").HEIGHT.median()
        vs["BMI"] = vs.WEIGHT / (vs.USUBJID.map(h) / 100.0) ** 2
        vs["WEIGHT"] = vs.WEIGHT.astype(float)
    pre = {"VS": "v_", "ECOG": "e_", "ECG": "g_", "QS1": "q_", "QS2": "q_"}
    for t, vars_ in LONG_VARS.items():
        df = vs if t == "VS" else tabs[t].copy()
        if t == "ECG" and len(df):
            df["QTCFTIME"] = df.QTCFTIME.clip(300, 650)
        if not len(df):
            continue
        S = _long_summary(df, "USUBJID", DAYCOL[t], [v for v in vars_ if v in df.columns], pre[t])
        F = F.join(S)
        F[f"n_{t}"] = df.groupby("USUBJID").size().reindex(F.index).fillna(0)
        F[f"n_{t}_days"] = df.groupby("USUBJID")[DAYCOL[t]].nunique().reindex(F.index).fillna(0)
    for t in LONG_VARS:
        if f"n_{t}" not in F:
            F[f"n_{t}"] = 0.0
    if "v_WEIGHT_base" in F:
        F["v_wpct"] = 100 * (F.v_WEIGHT_late - F.v_WEIGHT_base) / F.v_WEIGHT_base
        F["v_wpct_last"] = 100 * (F.v_WEIGHT_last - F.v_WEIGHT_first) / F.v_WEIGHT_first
    if "e_ECOG_max" in F:
        F["e_worse"] = (F.e_ECOG_last > F.e_ECOG_first).astype(float).where(F.e_ECOG_last.notna())
    # prior systemic therapy
    m = tabs["PriorMED"]
    if len(m):
        g = m.groupby("USUBJID")
        F["m_n"] = g.size()
        F["m_nclass"] = g.PTMEDNAM.nunique()
        for k in range(1, 7):
            F[f"m_cls{k}"] = (m.PTMEDNAM == k).groupby(m.USUBJID).sum()
        for k in (1, 2, 3):
            F[f"m_set{k}"] = (m.PTMEDSET == k).groupby(m.USUBJID).sum()
        F["m_reas_prog"] = (m.PTMEDREAS == 1).groupby(m.USUBJID).sum()
        F["m_resp_pd"] = (m.PTMEDBRESP == 4).groupby(m.USUBJID).sum()
        F["m_resp_best"] = g.PTMEDBRESP.min()
        F["m_last_end"] = -g.PTMEDENDDAY.max()
        F["m_first_start"] = -g.PTMEDSTARTDAY.min()
        F["m_last_start"] = -g.PTMEDSTARTDAY.max()
        F["m_ongoing"] = (m.PTMEDENDDAY.isna() | (m.PTMEDENDDAY > 0)).groupby(m.USUBJID).sum()
        F["m_recent_met"] = ((m.PTMEDSET == 3) & (m.PTMEDSTARTDAY > -730)).groupby(m.USUBJID).sum()
    r = tabs["PriorRAD"]
    if len(r):
        g = r.groupby("USUBJID")
        F["r_n"] = g.size()
        F["r_last_end"] = -g.RADIOENDDAY.max()
        F["r_first_start"] = -g.RADIOSTARTDAY.min()
        for k in range(1, 7):
            F[f"r_loc{k}"] = (r.RADIOLOC == k).groupby(r.USUBJID).sum()
        for k in (1, 2, 3):
            F[f"r_set{k}"] = (r.RADIOSET == k).groupby(r.USUBJID).sum()
    s = tabs["PriorSUR"]
    if len(s):
        g = s.groupby("USUBJID")
        F["s_n"] = g.size()
        F["s_last"] = -g.SURGERYDAY.max()
        F["s_first"] = -g.SURGERYDAY.min()
        F["s_resid"] = (s.SURGERYRESIDIS == 1).groupby(s.USUBJID).sum()
        F["s_resid_unk"] = (s.SURGERYRESIDIS == 99).groupby(s.USUBJID).sum()
    for c in ("m_n", "r_n", "s_n"):
        if c in F:
            F[c] = F[c].fillna(0)
    for c in [c for c in F.columns if c.startswith(("m_cls", "m_set", "m_reas", "m_resp_pd", "m_ongoing", "m_recent", "r_loc", "r_set", "s_resid"))]:
        F[c] = F[c].fillna(0)
    F["n_prior_any"] = F.get("m_n", 0) + F.get("r_n", 0) + F.get("s_n", 0)
    # history length: earliest of diagnosis, first prior therapy, first surgery
    hist = [c for c in ("p_dx_days", "m_first_start", "r_first_start", "s_first") if c in F]
    F["p_hist_days"] = F[hist].max(axis=1)
    return F.astype(float)


def feature_groups(cols):
    """Name the column groups used by the feature-set switches and the stress test."""
    G = {"schedule": [c for c in cols if c.startswith("n_")],
         "recording": [c for c in cols if c.startswith(RECORDING_COLS)],
         "sparse": [c for c in cols if c.startswith(SPARSE_PREFIX)],
         "long": [c for c in cols if c[:2] in ("v_", "e_", "g_", "q_")],
         "prior": [c for c in cols if c[:2] in ("m_", "r_", "s_")],
         "patient": [c for c in cols if c.startswith("p_")]}
    return G


def usable_columns(F_train, min_nonzero=10):
    """Drop columns that are constant in train (the trial-only aliases among them) or nearly empty."""
    keep = []
    for c in F_train.columns:
        x = F_train[c]
        if x.nunique(dropna=True) <= 1:
            continue
        if (x.fillna(0) != x.fillna(0).mode().iloc[0]).sum() < min_nonzero:
            continue
        keep.append(c)
    return keep

t0 = time.perf_counter()
F_all = build_features(train, tabs)
F_test = build_features(test, test_tabs).reindex(columns=F_all.columns)
keep = usable_columns(F_all)
G = feature_groups(keep)
print(f"built {F_all.shape[1]} columns in {time.perf_counter() - t0:.2f} s; {len(keep)} usable;",
      {k: len(v) for k, v in G.items()})
T, E = train.PROGRESSDAY.values.astype(float), train.PROGRESS.values.astype(int)
F = F_all[keep].reset_index(drop=True)
FT = F_test[keep].reset_index(drop=True)
CORE = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
NOSCHED = [c for c in keep if c not in G["schedule"]]
print("core set", len(CORE), "| core + sparse", len(NOSCHED))

def make_folds(T, E, k=5, repeats=5, seed=0):
    """Repeated stratified K-fold on event x time-quartile bins. Returns a list of (repeat, train_idx, valid_idx)."""
    T = np.asarray(T); E = np.asarray(E)
    q = np.searchsorted(np.quantile(T, [0.25, 0.5, 0.75]), T, side="right")
    strata = E * 4 + q
    out = []
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        fold = np.empty(len(T), int)
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            rng.shuffle(idx)
            fold[idx] = (np.arange(len(idx)) + rng.integers(k)) % k
        for f in range(k):
            out.append((r, np.where(fold != f)[0], np.where(fold == f)[0]))
    return out


def trial_like_mask(F):
    """Patients with vitals, ECOG, ECG and QoL records: the completeness a trial guarantees."""
    need = [c for c in ("n_VS", "n_ECOG", "n_ECG", "n_QS1") if c in F]
    return (F[need] > 0).all(axis=1).values


def trial_shift(Fv, Ftr, seed=0):
    """Simulated STUDYTYPE 1 conditions on a validation frame (stress test):
    schedule counts set to a protocol-like constant (train 90th percentile) and has-table flags on,
    recording-sensitive counts inflated by Poisson noise (trials record conmeds, history and AEs exhaustively).
    QRS/PR are not features, so their absence in the trial needs no simulation."""
    rng = np.random.default_rng(seed)
    X = Fv.copy()
    for c in [c for c in X.columns if c.startswith("n_")]:
        X[c] = np.nanquantile(Ftr[c].values, 0.9)
    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        if c in X:
            lam = max(float(np.nanmean(Ftr[c].values)), 0.5)
            X[c] = X[c] + rng.poisson(lam, len(X))
    return X


def run_cv(make_model, F, T, E, folds, stress=True, verbose=False):
    """Fit make_model() on each training split, score Harrell's C on the validation split.
    Returns dict with per-fold C, mean and SE over repeat means, OOF risk per repeat, stress C."""
    T = np.asarray(T, float); E = np.asarray(E, int)
    tl = trial_like_mask(F)
    reps = sorted(set(r for r, _, _ in folds))
    oof = np.full((len(reps), len(T)), np.nan)
    cs, ss, sb = [], [], []
    for r, tr, va in folds:
        m = make_model()
        m.fit(F.iloc[tr], T[tr], E[tr])
        p = m.predict(F.iloc[va])
        oof[reps.index(r), va] = p
        cs.append((r, cindex(T[va], E[va], p)))
        if stress:
            v2 = va[tl[va]]
            p2 = m.predict(trial_shift(F.iloc[v2], F.iloc[tr], seed=r * 100 + len(cs)))
            ss.append((r, cindex(T[v2], E[v2], p2)))
            sb.append((r, cindex(T[v2], E[v2], p[tl[va]])))
    def agg(lst):
        if not lst:
            return np.nan, np.nan
        by = pd.DataFrame(lst, columns=["r", "c"]).groupby("r").c.mean()
        return float(by.mean()), float(by.std(ddof=1) / np.sqrt(len(by))) if len(by) > 1 else np.nan
    res = {"c": agg(cs), "stress": agg(ss), "stress_base": agg(sb), "fold_c": [c for _, c in cs], "oof": oof}
    res["oof_c"] = float(np.mean([cindex(T, E, o) for o in oof]))
    return res

def _prep_fit(X, clip=True):
    """Median impute + missing flags for columns with >5% missing + 1/99% clip + z-score. Returns a state dict."""
    X = X.astype(float)
    med = X.median()
    miss = [c for c in X.columns if X[c].isna().mean() > 0.05]
    lo, hi = X.quantile(0.01), X.quantile(0.99)
    Z = X.fillna(med)
    if clip:
        Z = Z.clip(lo, hi, axis=1)
    Z = pd.concat([Z, X[miss].isna().astype(float).add_prefix("isna_")], axis=1)
    mu, sd = Z.mean(), Z.std().replace(0, 1)
    return {"med": med, "miss": miss, "lo": lo, "hi": hi, "mu": mu, "sd": sd, "clip": clip}


def _prep_apply(st, X):
    X = X.astype(float)
    Z = X.fillna(st["med"])
    if st["clip"]:
        Z = Z.clip(st["lo"], st["hi"], axis=1)
    Z = pd.concat([Z, X[st["miss"]].isna().astype(float).add_prefix("isna_")], axis=1)
    return ((Z - st["mu"]) / st["sd"]).fillna(0).values


def cox_negloglik(beta, Z, T, E, l2):
    """Breslow negative log partial likelihood + 0.5*l2*|beta|^2, and its gradient. Z rows sorted by time desc."""
    eta = Z @ beta
    eta -= eta.max()
    w = np.exp(eta)
    S0 = np.cumsum(w)
    S1 = np.cumsum(w[:, None] * Z, axis=0)
    # ties: risk set at time t includes all with T >= t; with rows sorted desc, use the last index of each tie block
    last = np.searchsorted(-T, -T, side="right") - 1
    S0t, S1t = S0[last], S1[last]
    ll = np.sum(E * (eta - np.log(S0t)))
    grad = Z[E == 1].sum(0) - (S1t[E == 1] / S0t[E == 1, None]).sum(0)
    n = len(T)
    return -ll / n + 0.5 * l2 * beta @ beta, -grad / n + l2 * beta


class CoxRidge:
    """Penalised Cox model, own numpy + L-BFGS (no lifelines needed). Risk = linear predictor."""
    def __init__(self, l2=0.05, cols=None):
        self.l2, self.cols = l2, cols

    def fit(self, X, T, E):
        from scipy.optimize import minimize
        X = X[self.cols] if self.cols else X
        self.st = _prep_fit(X)
        Z = _prep_apply(self.st, X)
        o = np.argsort(-np.asarray(T), kind="stable")
        Z, T, E = Z[o], np.asarray(T, float)[o], np.asarray(E, float)[o]
        r = minimize(cox_negloglik, np.zeros(Z.shape[1]), args=(Z, T, E, self.l2), jac=True, method="L-BFGS-B",
                     options={"maxiter": 500})
        self.beta = r.x
        return self

    def predict(self, X):
        X = X[self.cols] if self.cols else X
        return _prep_apply(self.st, X) @ self.beta


def martingale_target(T, E):
    """Martingale residual E - H0(T) under the Nelson-Aalen null model: a per-patient regression target
    whose larger values mean earlier-than-expected events. Lets any regressor act as a survival ranker."""
    T = np.asarray(T, float); E = np.asarray(E, float)
    ut = np.unique(T)
    d = np.array([E[T == t].sum() for t in ut])
    nrisk = np.array([(T >= t).sum() for t in ut])
    H = np.cumsum(d / nrisk)
    return E - H[np.searchsorted(ut, T)]


class XGBCox:
    """XGBoost with the Cox partial-likelihood objective; NaN handled natively."""
    def __init__(self, cols=None, **kw):
        self.cols = cols
        self.kw = dict(objective="survival:cox", eta=0.02, max_depth=2, subsample=0.8, colsample_bynode=0.5,
                       min_child_weight=5, reg_lambda=5.0, nthread=2, verbosity=0)
        self.rounds = kw.pop("rounds", 400)
        self.kw.update(kw)

    def fit(self, X, T, E):
        import xgboost as xgb
        X = X[self.cols] if self.cols else X
        y = np.where(np.asarray(E) == 1, np.asarray(T, float), -np.asarray(T, float))
        self.m = xgb.train(self.kw, xgb.DMatrix(X.values, label=y), self.rounds)
        return self

    def predict(self, X):
        import xgboost as xgb
        X = X[self.cols] if self.cols else X
        return self.m.predict(xgb.DMatrix(X.values), output_margin=True)


class ETMart:
    """Extra-trees regression on martingale residuals (median-imputed + missing flags)."""
    def __init__(self, cols=None, n=500, leaf=20, mf=0.3, seed=0, kind="et"):
        self.cols, self.n, self.leaf, self.mf, self.seed, self.kind = cols, n, leaf, mf, seed, kind

    def fit(self, X, T, E):
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
        X = X[self.cols] if self.cols else X
        self.st = _prep_fit(X, clip=False)
        M = ExtraTreesRegressor if self.kind == "et" else RandomForestRegressor
        self.m = M(n_estimators=self.n, min_samples_leaf=self.leaf, max_features=self.mf, n_jobs=2,
                   random_state=self.seed).fit(_prep_apply(self.st, X), martingale_target(T, E))
        return self

    def predict(self, X):
        X = X[self.cols] if self.cols else X
        return self.m.predict(_prep_apply(self.st, X))


class RSF:
    """scikit-survival random survival forest (or extra survival trees); risk = predicted cumulative hazard sum."""
    def __init__(self, cols=None, n=300, leaf=15, mf=0.3, seed=0, extra=False):
        self.cols, self.n, self.leaf, self.mf, self.seed, self.extra = cols, n, leaf, mf, seed, extra

    def fit(self, X, T, E):
        from sksurv.ensemble import RandomSurvivalForest, ExtraSurvivalTrees
        X = X[self.cols] if self.cols else X
        self.st = _prep_fit(X, clip=False)
        y = np.array(list(zip(np.asarray(E, bool), np.asarray(T, float))), dtype=[("e", bool), ("t", float)])
        M = ExtraSurvivalTrees if self.extra else RandomSurvivalForest
        self.m = M(n_estimators=self.n, min_samples_leaf=self.leaf, max_features=self.mf, n_jobs=2,
                   random_state=self.seed, low_memory=True).fit(_prep_apply(self.st, X), y)
        return self

    def predict(self, X):
        X = X[self.cols] if self.cols else X
        return self.m.predict(_prep_apply(self.st, X))

def rank01(x):
    """Ranks scaled to (0, 1]; ties share their average rank. Only order matters for Harrell's C."""
    return pd.Series(np.asarray(x, float)).rank(method="average").values / max(len(x), 1)


class RankEnsemble:
    """Fit several survival rankers and average their within-batch ranks with fixed weights.
    Rank averaging makes members on different scales (log-hazard, martingale residual, cumulative hazard) comparable."""
    def __init__(self, members, weights=None):
        self.members, self.weights = members, weights

    def fit(self, X, T, E):
        self.fitted = [m().fit(X, T, E) for m in self.members]
        return self

    def predict_members(self, X):
        return np.column_stack([rank01(m.predict(X)) for m in self.fitted])

    def predict(self, X):
        P = self.predict_members(X)
        w = np.ones(P.shape[1]) if self.weights is None else np.asarray(self.weights, float)
        return P @ (w / w.sum())

folds = make_folds(T, E, k=5, repeats=N_REPEATS, seed=SEED)
ENSEMBLE = lambda: RankEnsemble([lambda: CoxRidge(l2=1.0, cols=CORE), lambda: XGBCox(cols=NOSCHED),
                                 lambda: ETMart(cols=CORE)])

# Compare on identical folds. Rank each model separately inside each study.
class DomainBlend:
    def fit(self, X, T, E):
        self.base = ENSEMBLE().fit(X, T, E)
        self.boost = [XGBCox(cols=cols, seed=seed, max_depth=d, rounds=r,
                            min_child_weight=8, reg_lambda=8.).fit(X,T,E)
                      for cols,seed,d,r in [(CORE,31,2,340),(NOSCHED,47,2,400),
                                             (NOSCHED,89,3,245),(CORE,97,1,540)]]
        self.trees = ETMart(cols=CORE,n=450,leaf=12,mf=.18,seed=73).fit(X,T,E)
        return self

    def predict(self, X):
        ridge, xgb0, et0 = self.base.predict_members(X).T
        bag = np.mean([rank01(m.predict(X)) for m in self.boost], axis=0)
        et = rank01(self.trees.predict(X))
        return .23*ridge + .47*(.25*xgb0 + .75*bag) + .30*(.55*et0 + .45*et)

from scipy.optimize import minimize
from scipy.special import expit
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

# Comparable pairs only. Aggregate the gradient by patient to avoid a pairs x features matrix.
class PairRisk:
    def fit(self, X, t, e):
        self.state = _prep_fit(X[CORE])
        z = _prep_apply(self.state, X[CORE])
        ok = (t[:,None] < t[None,:]) | ((t[:,None] == t[None,:]) & (e[None,:] == 0))
        i, j = np.where(ok & (e[:,None] == 1))
        def objective(w):
            s = z @ w
            d = s[j] - s[i]
            g = expit(d) / len(i)
            grad = np.bincount(j,g,len(t)) - np.bincount(i,g,len(t))
            return np.logaddexp(0,d).mean() + .75*(w@w), z.T @ grad + 1.5*w
        with threadpool_limits(limits=1, user_api='blas'):
            self.w = minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B').x
        return self
    def predict(self, X):
        return _prep_apply(self.state,X[CORE]) @ self.w

clinical = [c for c in CORE if c.startswith(('p_', 'm_', 'r_', 's_', 'e_', 'q_'))]
class Panel:
    def fit(self, X, t, e):
        self.v1 = DomainBlend().fit(X,t,e)
        self.pair = PairRisk().fit(X,t,e)
        self.cat = CatBoostRegressor(loss_function='Cox',iterations=360,depth=4,
            learning_rate=.028,l2_leaf_reg=8,random_seed=184,thread_count=3,
            verbose=False,allow_writing_files=False).fit(X[NOSCHED].values,np.where(e==1,t,-t))
        self.small = XGBCox(cols=clinical,seed=57,rounds=300,max_depth=2).fit(X,t,e)
        return self
    def predict(self,X):
        old = .65*self.v1.base.predict(X) + .35*self.v1.predict(X)
        pair = rank01(self.pair.predict(X))
        cat = rank01(self.cat.predict(X[NOSCHED].values))
        small = rank01(self.small.predict(X))
        return np.column_stack([old,.76*old+.24*pair,.72*old+.28*cat,
                                .78*old+.22*small,.55*old+.15*(pair+cat+small)])

def scores(y, event, P):
    return [cindex(y,event,p) for p in P.T]

names2 = ['V1','Pair','CatCox','Clinical','Mix']
proxy = trial_like_mask(F)
cv2, stress2 = [], []
for k,(rep,tr,va) in enumerate(folds,1):
    panel = Panel().fit(F.iloc[tr],T[tr],E[tr])
    cv2.append(scores(T[va],E[va],panel.predict(F.iloc[va])))
    ids = va[proxy[va]]
    shifted = trial_shift(F.iloc[ids],F.iloc[tr],seed=rep*100+k)
    stress2.append(scores(T[ids],E[ids],panel.predict(shifted)))
    if k % 5 == 0:
        print('Folds',k,'mean C',np.mean(cv2,axis=0).round(6),flush=True)

cv2,stress2 = np.array(cv2),np.array(stress2)
d = cv2-cv2[:,[0]]
gain = d.mean(0)
shift = stress2.mean(0)-stress2[:,0].mean()
wins = (d>0).sum(0)
report = pd.DataFrame(dict(C=cv2.mean(0),delta=gain,stress=stress2.mean(0),
                           stress_delta=shift,wins=wins),index=names2)
print(report.round(6).to_string())
keep2 = (gain>0) & (shift>=0) & (wins>=8)
choice = int(np.argmax(np.where(keep2,gain+.3*shift,0.)))
print('Selected',names2[choice],flush=True)
model = Panel().fit(F,T,E)
assert test.STUDYTYPE.notna().all() and test.USUBJID.notna().all()
pred = np.full(len(test),np.nan)
for study,idx in test.groupby('STUDYTYPE').indices.items():
    pred[idx] = rank01(model.predict(FT.iloc[idx])[:,choice])
sub = pd.DataFrame({'USUBJID':test.USUBJID.values, 'prediction':pred})
assert sub.USUBJID.is_unique and np.isfinite(pred).all() and len(sub)==len(test)
sub.to_csv('submission.csv',index=False,encoding='utf-8')
print('Validated submission', sub.shape)
