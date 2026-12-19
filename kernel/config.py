"""Submission config (v4 = probe p3): v3 families on features without AE / conmed / history counts.

BLEND = [(model, featset, weight, kwargs, seeds)]. Public LB 0.70, registry CV 0.640.
"""
BLEND = [
    ("coxen", "curated_nocount", 0.2, dict(alpha=0.03, l1_ratio=0.9), [None]),
    ("coxen", "noschedcore_nocount", 0.2, dict(alpha=0.04, l1_ratio=0.9), [None]),
    ("xgb", "curated_nocount", 0.2, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
    ("pairrank", "curated_nocount", 0.2, dict(l2=0.75), [None]),
    ("etmart", "curated_nocount", 0.2, dict(leaf=15, mf=0.3), [0, 1, 2]),
]
