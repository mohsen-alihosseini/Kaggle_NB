"""Blend b2: v5 (ours) + kalidenaiarys' public clinical Cox recipe (LB 0.71, Apache 2.0), equal rank weights per study type."""
BLEND = [
    ("coxen", "dom_nocount", 1, dict(alpha=0.03, l1_ratio=0.9), [None]),
    ("coxen", "noschedcore_dom", 1, dict(alpha=0.04, l1_ratio=0.9), [None]),
    ("xgb", "curated_nocount", 1, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
    ("pairrank", "dom_nocount", 1, dict(l2=0.75), [None]),
    ("etmart", "dom_nocount", 1, dict(leaf=15, mf=0.3), [0, 1, 2]),
    ("kpair", "dom_nocount", 1, dict(g=0.3, l2=0.015), [None]),
]

OWN_WEIGHT = 1.0
EXTERNAL = [("kal_clinical_cox", 1.0)]
