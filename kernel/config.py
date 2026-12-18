"""Submission config: BLEND = [(model, featset, weight, kwargs, seeds)]."""
BLEND = [
    ("coxridge", "curated", 0.35, dict(l2=0.3), [None]),
    ("xgb", "curated", 0.35, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
    ("xgb", "nosched", 0.15, dict(max_depth=1, n_estimators=500), [0, 1, 2]),
    ("etmart", "curated2", 0.15, dict(), [0, 1, 2]),
]
