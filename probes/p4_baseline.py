"""Probe 4: v3 on baseline facts only (no on-treatment trends, no counts)."""
BLEND = [
    ("coxen", "baseline_only", 0.25, dict(alpha=0.03, l1_ratio=0.9), [None]),
    ("xgb", "baseline_only", 0.25, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
    ("pairrank", "baseline_only", 0.25, dict(l2=0.75), [None]),
    ("etmart", "baseline_only", 0.25, dict(leaf=15, mf=0.3), [0, 1, 2]),
]
