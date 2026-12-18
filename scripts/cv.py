"""Repeated stratified K-fold CV of each model / feature set with the competition metric.

usage: .venv/bin/python scripts/cv.py --models cox rsf xgb cat --featsets core all
"""
import argparse
import json
import os
import sys
import time as _time

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from nbpfs.features import build_features, load_split  # noqa: E402
from nbpfs.metric import cindex  # noqa: E402
from nbpfs.models import MODELS, rank01, select_columns  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--featsets", nargs="+", default=["core", "all"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    base, tabs = load_split(os.path.join(ROOT, "data"), "train")
    X = build_features(base, tabs)
    y = base.set_index("USUBJID").loc[X.index]
    e, t = y["PROGRESS"].values, y["PROGRESSDAY"].values
    print("features:", X.shape)

    os.makedirs(os.path.join(ROOT, "oof"), exist_ok=True)
    rskf = RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeats, random_state=42)
    splits = list(rskf.split(X, e))
    results = {}
    oofs = {}
    for fs in args.featsets:
        cols = select_columns(X, X, fs)
        for name in args.models:
            t0 = _time.time()
            oof = np.zeros((args.repeats, len(X)))
            scores = []
            for k, (tr, va) in enumerate(splits):
                r = k // args.folds
                p = MODELS[name](X.iloc[tr][cols], e[tr], t[tr], X.iloc[va][cols])
                oof[r, va] = p
                scores.append(cindex(t[va], e[va], p))
            rep = [cindex(t, e, oof[r]) for r in range(args.repeats)]
            key = f"{name}|{fs}"
            results[key] = dict(fold_mean=float(np.mean(scores)), fold_std=float(np.std(scores)),
                                oof=float(np.mean(rep)), ncols=len(cols),
                                sec=round(_time.time() - t0, 1))
            oofs[key] = np.mean([rank01(o) for o in oof], axis=0)
            print(f"{key:14s} fold {np.mean(scores):.4f}±{np.std(scores):.4f}  "
                  f"oof {np.mean(rep):.4f}  ncols={len(cols)}  {results[key]['sec']}s", flush=True)

    if len(oofs) > 1:
        blend = np.mean(list(oofs.values()), axis=0)
        print(f"{'rank-blend':14s} oof {cindex(t, e, blend):.4f}")
    pd.DataFrame(oofs, index=X.index).to_csv(os.path.join(ROOT, "oof", "oof_latest.csv"))
    with open(os.path.join(ROOT, "oof", "cv_latest.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
