"""Feature engineering for the Novartis breast cancer PFS competition.

Pure pandas/numpy, no repo imports: this file is inlined into the Kaggle
submission script by scripts/build_kernel.py.
"""
import os

import numpy as np
import pandas as pd

ID = "USUBJID"
TARGETS = ["PROGRESS", "PROGRESSDAY"]
TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]

# Columns that are never informative across domains:
#  - QRSINTERV / PRINTERV are always missing for STUDYTYPE=1
DROP_LONG = {"ECG": ["QRSINTERV", "PRINTERV"]}


def load_split(data_dir: str, split: str):
    base = pd.read_csv(os.path.join(data_dir, f"{split}.csv"))
    tabs = {}
    for t in TABLES:
        p = os.path.join(data_dir, split, f"{t}.csv")
        tabs[t] = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=[ID])
    return base, tabs


def _long_summary(df: pd.DataFrame, day_col: str, value_cols, prefix: str) -> pd.DataFrame:
    """first / last / min / max / mean / slope-ish delta per patient for each value column."""
    if df.empty:
        return pd.DataFrame(columns=[ID]).set_index(ID)
    df = df.sort_values([ID, day_col])
    g = df.groupby(ID)
    out = {}
    for c in value_cols:
        s = g[c]
        first = s.first()
        last = s.last()
        out[f"{prefix}_{c}_first"] = first
        out[f"{prefix}_{c}_last"] = last
        out[f"{prefix}_{c}_mean"] = s.mean()
        out[f"{prefix}_{c}_min"] = s.min()
        out[f"{prefix}_{c}_max"] = s.max()
        out[f"{prefix}_{c}_delta"] = last - first
    out[f"{prefix}_n"] = g.size()
    out[f"{prefix}_lastday"] = g[day_col].max()
    return pd.DataFrame(out)


def build_features(base: pd.DataFrame, tabs: dict) -> pd.DataFrame:
    X = base.drop(columns=[c for c in TARGETS if c in base.columns]).set_index(ID)

    # ---- static engineered features
    X["n_metasites"] = X[[f"METALOC{i}" for i in range(1, 7)]].sum(axis=1)
    X["stage_shift"] = X["STAGEBSL"] - X["STAGEINIT"]
    X["de_novo"] = (X["STAGEINIT"] == 8).astype(float)
    X["years_since_dx"] = -X["STAGEINITDAY"] / 365.25
    X["HISTGRAD_c"] = X["HISTGRAD"].where(X["HISTGRAD"] != 99)
    X["ETHNIC_c"] = X["ETHNIC"].where(X["ETHNIC"] < 97)
    X["n_therapy"] = X[[f"THERAPY{i}" for i in range(1, 6)]].sum(axis=1)
    X["endocrine_partner"] = np.select(
        [X["THERAPY1"] == 1, X["THERAPY2"] == 1, X["THERAPY3"] == 1], [1, 2, 3], 0)

    # ---- vital signs
    vs = tabs["VS"].copy()
    if not vs.empty:
        vs["BMI"] = vs["WEIGHT"] / (vs["HEIGHT"] / 100) ** 2
        vs.loc[(vs["BMI"] < 12) | (vs["BMI"] > 70), "BMI"] = np.nan
    X = X.join(_long_summary(vs, "VSTESTDAY",
                             ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI"], "VS"))
    if "VS_WEIGHT_first" in X:
        X["VS_weight_pctchg"] = X["VS_WEIGHT_delta"] / X["VS_WEIGHT_first"]

    # ---- ECOG
    X = X.join(_long_summary(tabs["ECOG"], "ECOGDAY", ["ECOG"], "ECOG"))

    # ---- ECG (drop study-specific missing columns)
    ecg = tabs["ECG"].drop(columns=DROP_LONG["ECG"], errors="ignore")
    X = X.join(_long_summary(ecg, "ECGDAY",
                             ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"], "ECG"))

    # ---- QoL
    X = X.join(_long_summary(tabs["QS1"], "QSDAY", ["SCORE1", "SCORE2", "SCORE3"], "QS1"))
    X = X.join(_long_summary(tabs["QS2"], "QSDAY", ["SCORE4", "SCORE5"], "QS2"))

    # ---- prior medication
    pm = tabs["PriorMED"]
    if not pm.empty:
        g = pm.groupby(ID)
        f = pd.DataFrame({
            "PM_n": g.size(),
            "PM_n_classes": g["PTMEDNAM"].nunique(),
            "PM_n_prog": g["PTMEDREAS"].apply(lambda s: (s == 1).sum()),
            "PM_best_resp": g["PTMEDBRESP"].min(),
            "PM_any_PD": g["PTMEDBRESP"].apply(lambda s: float((s == 4).any())),
            "PM_n_other_setting": g["PTMEDSET"].apply(lambda s: (s == 3).sum()),
            "PM_first_day": g["PTMEDSTARTDAY"].min(),
            "PM_last_end": g["PTMEDENDDAY"].max(),
            "PM_ongoing": g["PTMEDENDDAY"].apply(lambda s: float(s.isna().any())),
        })
        for k in range(1, 7):
            f[f"PM_cls{k}"] = g["PTMEDNAM"].apply(lambda s, k=k: float((s == k).any()))
        X = X.join(f)

    # ---- prior radiotherapy
    pr = tabs["PriorRAD"]
    if not pr.empty:
        g = pr.groupby(ID)
        f = pd.DataFrame({
            "RAD_n": g.size(),
            "RAD_last_day": g["RADIOSTARTDAY"].max(),
            "RAD_n_other_setting": g["RADIOSET"].apply(lambda s: (s == 3).sum()),
        })
        for k in range(1, 7):
            f[f"RAD_loc{k}"] = g["RADIOLOC"].apply(lambda s, k=k: float((s == k).any()))
        X = X.join(f)

    # ---- prior surgery
    ps = tabs["PriorSUR"]
    if not ps.empty:
        g = ps.groupby(ID)
        X = X.join(pd.DataFrame({
            "SUR_n": g.size(),
            "SUR_last_day": g["SURGERYDAY"].max(),
            "SUR_resid": g["SURGERYRESIDIS"].apply(lambda s: float((s == 1).any())),
        }))

    # count columns for tables where absence means "none"
    for c in ["PM_n", "RAD_n", "SUR_n", "PM_n_prog", "PM_n_other_setting", "RAD_n_other_setting"]:
        if c not in X:
            X[c] = np.nan
        X[c] = X[c].fillna(0)

    # ---- treatment-history recency (prior endocrine resistance proxy).
    # "No record" is treated as "very long ago" so the feature is monotone in recency.
    if not pm.empty:
        pmx = pm.copy()
        pmx["end_or_start"] = pmx["PTMEDENDDAY"].fillna(0).where(
            pmx["PTMEDENDDAY"].notna() | pmx["PTMEDSTARTDAY"].isna(), 0)
        g = pmx.groupby(ID)
        adv = pmx[pmx["PTMEDSET"] == 3].groupby(ID)
        X = X.join(pd.DataFrame({
            "PM_recent_any": g["end_or_start"].max(),
            "PM_recent_start": g["PTMEDSTARTDAY"].max(),
        }))
        X = X.join(pd.DataFrame({"PM_adv_n": adv.size(),
                                 "PM_adv_recent": adv["end_or_start"].max()}))
    for c in ["PM_recent_any", "PM_recent_start", "PM_adv_recent"]:
        if c not in X:
            X[c] = np.nan
    X["PM_adv_n"] = X.get("PM_adv_n", pd.Series(np.nan, index=X.index)).fillna(0)
    old = -20000.0
    X["rec_med"] = X["PM_recent_any"].fillna(old)
    X["rec_med_start"] = X["PM_recent_start"].fillna(old)
    X["rec_med_adv"] = X["PM_adv_recent"].fillna(old)
    X["rec_rad"] = X.get("RAD_last_day", pd.Series(np.nan, index=X.index)).fillna(old)
    X["rec_sur"] = X.get("SUR_last_day", pd.Series(np.nan, index=X.index)).fillna(old)
    X["rec_any"] = X[["rec_med", "rec_rad", "rec_sur"]].max(axis=1)
    X["prior_within_1y"] = (X["rec_med"] > -365).astype(float)
    X["log_rec_med"] = -np.log1p(-X["rec_med"].clip(upper=0))
    X["log_rec_rad"] = -np.log1p(-X["rec_rad"].clip(upper=0))
    X["log_rec_sur"] = -np.log1p(-X["rec_sur"].clip(upper=0))
    X["log_rec_any"] = -np.log1p(-X["rec_any"].clip(upper=0))
    X["log_dx_yrs"] = np.log1p(X["years_since_dx"].clip(lower=0))
    return X
