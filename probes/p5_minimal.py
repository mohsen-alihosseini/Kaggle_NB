"""Probe 5: ~19 established prognostic factors only."""
BLEND = [
    ("coxen", "minimal", 1 / 3, dict(alpha=0.02, l1_ratio=0.5), [None]),
    ("xgb", "minimal", 1 / 3, dict(max_depth=1, n_estimators=300), [0, 1, 2, 3, 4]),
    ("pairrank", "minimal", 1 / 3, dict(l2=0.5), [None]),
]
