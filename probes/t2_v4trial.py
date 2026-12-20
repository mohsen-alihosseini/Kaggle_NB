"""Probe T2: trial half of v4 alone (count-free curated, no domain feats); trial C = 2*LB - 0.5."""
MASK_STUDY = 2
BLEND = [
    ("coxen", "curated_nocount", 0.2, dict(alpha=0.03, l1_ratio=0.9), [None]),
    ("coxen", "noschedcore_nocount", 0.2, dict(alpha=0.04, l1_ratio=0.9), [None]),
    ("xgb", "curated_nocount", 0.2, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
    ("pairrank", "curated_nocount", 0.2, dict(l2=0.75), [None]),
    ("etmart", "curated_nocount", 0.2, dict(leaf=15, mf=0.3), [0, 1, 2]),
]
