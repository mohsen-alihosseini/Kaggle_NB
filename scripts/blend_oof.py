"""Equal-weight rank blends of saved member OOFs (oof/members_R*.pkl). usage: blend_oof.py R 'a+b+c' ..."""
import sys, glob, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from nbpfs.metric import cindex
R = sys.argv[1]; M = {}
for f in sorted(glob.glob(os.path.join(ROOT, "oof", f"members_R{R}*.pkl"))):
    s = pd.read_pickle(f); e, t = s.pop("e"), s.pop("t"); M.update(s)
for k, v in M.items():
    print(f"{k:12s} {np.mean([cindex(t, e, r) for r in v]):.4f}")
for spec in sys.argv[2:]:
    names = spec.split("+"); o = np.mean([M[n] for n in names], 0)
    per = [cindex(t, e, r) for r in o]
    print(f"BLEND {spec:50s} {np.mean(per):.4f}  per-repeat {np.round(per, 4)}")
