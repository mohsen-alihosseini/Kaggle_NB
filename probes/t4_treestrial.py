"""Probe T4: trial half of p7 (trees only, count-free); trial C = 2*LB - 0.5."""
MASK_STUDY = 2
BLEND = [
    ("xgb", "curated_nocount", 0.25, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
    ("xgb", "noschedcore_nocount", 0.25, dict(max_depth=1, n_estimators=500), [0, 1, 2]),
    ("xgb", "curated_nocount", 0.25, dict(max_depth=2, n_estimators=300), [0, 1, 2]),
    ("etmart", "curated_nocount", 0.25, dict(leaf=15, mf=0.3), [0, 1, 2]),
]
