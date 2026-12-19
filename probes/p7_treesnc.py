"""Probe 7: trees-only on the count-free features (p2 rebased on v4)."""
BLEND = [
    ("xgb", "curated_nocount", 0.25, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
    ("xgb", "noschedcore_nocount", 0.25, dict(max_depth=1, n_estimators=500), [0, 1, 2]),
    ("xgb", "curated_nocount", 0.25, dict(max_depth=2, n_estimators=300), [0, 1, 2]),
    ("etmart", "curated_nocount", 0.25, dict(leaf=15, mf=0.3), [0, 1, 2]),
]
