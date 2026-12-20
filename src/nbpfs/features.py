"""Feature engineering for the Novartis breast cancer PFS competition.

Pure pandas/numpy, no repo imports: this file is inlined into the Kaggle
submission script by scripts/build_kernel.py.
"""
import os
import re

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
        # baseline (nearest Day 0, <= Day 14), first follow-up (last value Day 56-99), change, slope/30d
        d = df[[ID, day_col, c]].dropna()
        early = d[d[day_col] <= 14].assign(_k=lambda z: np.where(z[day_col] <= 0, -z[day_col],
                                                                    1000 + z[day_col]))
        bse = early.sort_values([ID, "_k"]).groupby(ID)[c].first()
        late = d[d[day_col] >= 56].groupby(ID)[c].last()
        out[f"{prefix}_{c}_base"] = bse
        out[f"{prefix}_{c}_late"] = late
        out[f"{prefix}_{c}_dlate"] = late - bse
        x, yv = d[day_col].astype(float), d[c].astype(float)
        S = pd.DataFrame({ID: d[ID], "x": x, "y": yv, "xx": x * x, "xy": x * yv}).groupby(ID).sum()
        nn = d.groupby(ID).size()
        den = nn * S["xx"] - S["x"] ** 2
        out[f"{prefix}_{c}_slope"] = ((nn * S["xy"] - S["x"] * S["y"]) / den.where(den > 1e-9)) * 30
    out[f"{prefix}_n"] = g.size()
    out[f"{prefix}_lastday"] = g[day_col].max()
    return pd.DataFrame(out)


def build_features(base: pd.DataFrame, tabs: dict) -> pd.DataFrame:
    X = base.drop(columns=[c for c in TARGETS if c in base.columns]).set_index(ID)
    # sparse MedDRA / ATC count blocks: blank means "no coded record" -> 0
    sparse = [c for c in X.columns if re.match(r"^(SAESOC|SAEHLG|CTCSOC|CTCHLG|MHSOC|MHHLG|CMATC)_\d+$", c)]
    X[sparse] = X[sparse].fillna(0)
    X["AEACNRIB1"] = (X["AEACNRIB"] == 1).astype(float)
    X["AEACNRIB2"] = (X["AEACNRIB"] == 2).astype(float)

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
    if "QTCFTIME" in ecg:
        ecg = ecg.assign(QTCFTIME=ecg["QTCFTIME"].clip(300, 650))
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

    # ---- endocrine resistance proxies: relapse soon after (adjuvant) therapy, not de novo
    nd = (X["de_novo"] == 0)
    X["relapse_2y"] = ((X["rec_med"] > -730) & nd).astype(float)
    X["relapse_5y"] = ((X["rec_med"] > -1826) & nd).astype(float)
    # masked drug classes 1-4 look endocrine-like (cls 5 is mostly old adjuvant/neoadjuvant, chemo-like)
    if not pm.empty:
        endo = pm[pm["PTMEDNAM"].isin([1, 2, 3, 4])].copy()
        endo["end"] = endo["PTMEDENDDAY"].fillna(0)
        X = X.join(endo.groupby(ID)["end"].max().rename("PM_endo_end"))
        chemo = pm[pm["PTMEDNAM"] == 5].copy()
        X = X.join(chemo.groupby(ID).size().rename("PM_cls5_n"))
    for c in ["PM_endo_end", "PM_cls5_n"]:
        if c not in X:
            X[c] = np.nan
    X["log_rec_endo"] = -np.log1p(-X["PM_endo_end"].fillna(old).clip(upper=0))
    X["PM_cls5_n"] = X["PM_cls5_n"].fillna(0)
    X = X.join(domain_features(X))
    return X.copy()


def domain_features(X: pd.DataFrame) -> pd.DataFrame:
    """D_ columns: time since prior therapy on a fading scale, liver-metastasis interactions, biology flags.

    Ideas from public notebooks (caoyupeng, Apache 2.0): 1 / (1 + days / tau) makes two months vs ten years
    matter but ten vs twelve years not (0 = never treated), and liver metastases modify other risk factors.
    """
    D = pd.DataFrame(index=X.index)
    fade = lambda day, tau: (1.0 / (1.0 + (-day).clip(lower=0) / tau)).fillna(0.0)   # day <= 0, NaN = none
    flag = lambda m: m.astype(float)
    rec = 1 - X["de_novo"]
    for tau in (365, 1095):
        D[f"D_fade_med_end_{tau}"] = fade(X["PM_recent_any"], tau)
        D[f"D_fade_med_start_{tau}"] = fade(X["PM_recent_start"], tau)
        D[f"D_fade_dx_{tau}"] = fade(X["STAGEINITDAY"].where(rec == 1), tau)
    D["D_fade_rad"] = fade(X.get("RAD_last_day", pd.Series(np.nan, index=X.index)), 730)
    D["D_fade_sur"] = fade(X.get("SUR_last_day", pd.Series(np.nan, index=X.index)), 730)
    D["D_fade_max"] = D[["D_fade_med_end_365", "D_fade_med_start_365", "D_fade_rad", "D_fade_sur"]].max(axis=1)
    D["D_endo_res"] = flag((X["PM_n_prog"] > 0) | ((X["PM_n"] > 0) & (X["rec_med"] > -365)))
    D["D_early_relapse"] = flag((rec == 1) & (X["years_since_dx"] < 5))
    liver = flag(X["METALOC4"] == 1)
    prneg = flag(X["RECSTATUS2"] == 0)
    young = flag(X["AGEGROUP"] <= 2)
    D["D_lv_recurrent"] = liver * rec
    D["D_lv_ecog"] = liver * (X.get("ECOG_ECOG_last", pd.Series(np.nan, index=X.index)).fillna(0.5) + 0.5)
    D["D_lv_grade"] = liver * X["HISTGRAD_c"].fillna(2)
    D["D_lv_prneg"] = liver * prneg
    D["D_lv_young"] = liver * young
    D["D_lv_recency"] = liver * D["D_fade_med_start_365"]
    D["D_lv_multi"] = liver * flag(X["n_metasites"] >= 2)
    D["D_visceral_n"] = X[["METALOC1", "METALOC3", "METALOC4", "METALOC5"]].sum(axis=1)
    D["D_bone_only"] = flag((X["METALOC2"] == 1) & (X["n_metasites"] == 1))
    D["D_prneg"] = prneg.where(X["RECSTATUS2"].notna())
    D["D_high"] = flag(X["HISTGRAD_c"] >= 3).where(X["HISTGRAD_c"].notna())
    D["D_high_prneg"] = D["D_high"].fillna(0) * prneg
    D["D_young"] = young
    D["D_young_pre"] = young * flag(X["MENOSTAT"] == 1)
    return D
