"""Quick CV of single members on the cv_blend folds (5-fold x R, random_state=7); saves rank OOFs for blending.

usage: .venv/bin/python scripts/cv_members.py R name:model:featset:json_kwargs ...
"""
import os, sys, json, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from nbpfs.features import build_features, load_split
from nbpfs.metric import cindex
from nbpfs.models import MODELS, rank01, select_columns

R = int(sys.argv[1])
b, tb = load_split(os.path.join(ROOT, "data"), "train")
X = build_features(b, tb); y = b.set_index("USUBJID").loc[X.index]
e, tt = y.PROGRESS.values, y.PROGRESSDAY.values.astype(float)
spl = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=R, random_state=7).split(X, e))
path = os.path.join(ROOT, "oof", f"members_R{R}{os.environ.get('TAG', '')}.pkl")
store = pd.read_pickle(path) if os.path.exists(path) else {"e": e, "t": tt}
for spec in sys.argv[2:]:
    name, model, fs, kw = spec.split(":", 3)
    kw = json.loads(kw) if kw else {}
    cols = select_columns(X, X, fs); o = np.zeros((R, len(e))); t0 = time.time()
    for k, (tr, va) in enumerate(spl):
        o[k // 5, va] = MODELS[model](X.iloc[tr][cols], e[tr], tt[tr], X.iloc[va][cols], **kw)
    o = np.array([rank01(r) for r in o]); store[name] = o
    print(f"{name:16s} ncols={len(cols):3d} C={np.mean([cindex(tt, e, r) for r in o]):.4f} ({time.time()-t0:.0f}s)", flush=True)
    pd.to_pickle(store, path)
