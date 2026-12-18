"""Probe 2: trees-only."""
BLEND = [
    ("xgb", "curated", 0.25, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
    ("xgb", "nosched", 0.25, dict(max_depth=1, n_estimators=500), [0, 1, 2]),
    ("xgb", "curated", 0.25, dict(max_depth=2, n_estimators=300), [0, 1, 2]),
    ("etmart", "curated", 0.25, dict(leaf=15, mf=0.3), [0, 1, 2]),
]
