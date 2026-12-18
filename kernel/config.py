"""Submission config: BLEND = [(model, featset, weight, kwargs, seeds)].

v3: equal-weight rank blend of five model families. Equal weights beat greedy-optimised weights
on a held-out half split (0.639 vs 0.633), so weights are not tuned.
"""
BLEND = [
    ("coxen", "curated", 0.2, dict(alpha=0.03, l1_ratio=0.9), [None]),
    ("coxen", "noschedcore", 0.2, dict(alpha=0.04, l1_ratio=0.9), [None]),
    ("xgb", "curated", 0.2, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
    ("pairrank", "curated", 0.2, dict(l2=0.75), [None]),
    ("etmart", "curated", 0.2, dict(leaf=15, mf=0.3), [0, 1, 2]),
]
