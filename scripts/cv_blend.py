"""CV the exact blend defined in kernel/config.py (5-fold x N repeats)."""
import os, sys, warnings
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "kernel"))
from nbpfs.features import build_features, load_split
from nbpfs.metric import cindex
from nbpfs.models import MODELS, rank01, select_columns
from config import BLEND

R = int(sys.argv[1]) if len(sys.argv) > 1 else 3
b, t = load_split(os.path.join(ROOT, "data"), "train")
X = build_features(b, t); y = b.set_index("USUBJID").loc[X.index]
e, tt = y.PROGRESS.values, y.PROGRESSDAY.values.astype(float)
spl = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=R, random_state=7).split(X, e))
tot = np.zeros((R, len(e)))
for name, fs, w, kw, seeds in BLEND:
    cols = select_columns(X, X, fs); o = np.zeros((R, len(e)))
    for k, (tr, va) in enumerate(spl):
        o[k // 5, va] = np.mean([MODELS[name](X.iloc[tr][cols], e[tr], tt[tr], X.iloc[va][cols],
                                              **(dict(kw, seed=s) if s is not None else kw)) for s in seeds[:1]], 0)
    o = np.array([rank01(r) for r in o]); tot += w * o
    print(f"{name:10s} {fs:10s} C={np.mean([cindex(tt, e, r) for r in o]):.4f}", flush=True)
print(f"BLEND C={np.mean([cindex(tt, e, r) for r in tot]):.4f}")
