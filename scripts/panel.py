"""Compute out-of-fold predictions for a panel of members on shared folds, plus a trial-shift stress test.

Stress test (a simulation, not a measurement): validation patients that have VS, ECOG, ECG and QoL
records (trial-like completeness); safety/history/conmed counts get extra Poisson noise because a trial
records them exhaustively. Saves oof/panel.pkl for blend search (scripts/blend_search.py).

usage: .venv/bin/python scripts/panel.py [repeats] [member ...]
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from nbpfs.features import build_features, load_split
from nbpfs.metric import cindex
from nbpfs.models import MODELS, rank01, select_columns

PANEL = {
    "ridge_cur": ("coxridge", "curated", dict(l2=0.3)),
    "ridge_cur_l1": ("coxridge", "curated", dict(l2=1.0)),
    "xgb1_cur": ("xgb", "curated", dict(max_depth=1, n_estimators=400)),
    "xgb2_cur": ("xgb", "curated", dict(max_depth=2, n_estimators=300)),
    "xgb1_cur2": ("xgb", "curated2", dict(max_depth=1, n_estimators=400)),
    "xgb1_nos": ("xgb", "nosched", dict(max_depth=1, n_estimators=500)),
    "et_cur2": ("etmart", "curated2", dict()),
    "et_cur": ("etmart", "curated", dict(leaf=15, mf=0.3)),
    "pair_cur": ("pairrank", "curated", dict(l2=0.75)),
    "pair_cur_l3": ("pairrank", "curated", dict(l2=3.0)),
    "pair_cur2": ("pairrank", "curated2", dict(l2=1.5)),
    "cat_cur": ("cat", "curated", dict(iterations=500, lr=0.03, depth=4)),
    "coxnet_cur": ("coxnet", "curated", dict(l1_ratio=0.9, alpha=0.02)),
    "coxen_cur": ("coxen", "curated", dict(l1_ratio=0.9, alpha=0.03)),
    "coxen_cur_b": ("coxen", "curated", dict(l1_ratio=0.5, alpha=0.04)),
    "coxen_cur2": ("coxen", "curated2", dict(l1_ratio=0.9, alpha=0.03)),
    "coxen_nsc": ("coxen", "noschedcore", dict(l1_ratio=0.9, alpha=0.04)),
}
COUNT_COLS = ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]


def trial_shift(Xv, Xtr, rng):
    X = Xv.copy()
    for c in COUNT_COLS:
        if c in X:
            X[c] = X[c] + rng.poisson(max(float(Xtr[c].mean()), 0.5), len(X))
    return X


def main():
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    names = sys.argv[2:] or list(PANEL)
    b, t = load_split(os.path.join(ROOT, "data"), "train")
    X = build_features(b, t); y = b.set_index("USUBJID").loc[X.index]
    e, tt = y.PROGRESS.values, y.PROGRESSDAY.values.astype(float)
    tl = X[["VS_n", "ECOG_n", "ECG_n", "QS1_n"]].notna().all(axis=1).values
    print("trial-like patients:", tl.sum())
    spl = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=R, random_state=7).split(X, e))
    out_path = os.path.join(ROOT, "oof", "panel.pkl")
    store = pd.read_pickle(out_path) if os.path.exists(out_path) else {}
    if store.get("R") != R:
        store = {"R": R, "e": e, "t": tt, "tl": tl, "oof": {}, "stress": {}}
    for nm in names:
        model, fs, kw = PANEL[nm]
        cols = select_columns(X, X, fs)
        o = np.zeros((R, len(e))); st = np.full((R, len(e)), np.nan)
        t0 = time.time()
        for k, (tr, va) in enumerate(spl):
            rng = np.random.default_rng(1000 + k)
            v2 = va[tl[va]]
            Xin = pd.concat([X.iloc[va][cols], trial_shift(X.iloc[v2][cols], X.iloc[tr][cols], rng)])
            p = MODELS[model](X.iloc[tr][cols], e[tr], tt[tr], Xin, **kw)
            o[k // 5, va] = p[:len(va)]
            st[k // 5, v2] = p[len(va):]
        store["oof"][nm], store["stress"][nm] = o, st
        c = np.mean([cindex(tt, e, r) for r in o])
        cs = np.mean([cindex(tt[tl], e[tl], r[tl]) for r in st])
        cb = np.mean([cindex(tt[tl], e[tl], r[tl]) for r in o])
        print(f"{nm:12s} C={c:.4f}  trial-like {cb:.4f} -> stressed {cs:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        pd.to_pickle(store, out_path)


if __name__ == "__main__":
    main()
