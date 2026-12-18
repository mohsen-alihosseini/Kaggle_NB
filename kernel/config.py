"""Submission config: feature set and blend = [(model, weight, kwargs, seeds)]."""
FEATSET = "curated"
BLEND = [
    ("coxridge", 0.5, dict(l2=0.3), [None]),
    ("xgb", 0.5, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
]
