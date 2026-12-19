"""Probe 6: v4 restricted to the curated features (drops the broad noschedcore member)."""
BLEND = [
    ("coxen", "curated_nocount", 0.25, dict(alpha=0.03, l1_ratio=0.9), [None]),
    ("xgb", "curated_nocount", 0.25, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
    ("pairrank", "curated_nocount", 0.25, dict(l2=0.75), [None]),
    ("etmart", "curated_nocount", 0.25, dict(leaf=15, mf=0.3), [0, 1, 2]),
]
