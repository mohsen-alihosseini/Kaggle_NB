"""Hybrid h4_treestrial: trial rows from p7 trees only (count-free), registry rows from v5. Registry half is fixed across h-probes,
so LB differences between them are trial-half differences (trial C vs t1 = v5: 0.74)."""
BLEND = [
    ("xgb", "curated_nocount", 0.25, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
    ("xgb", "noschedcore_nocount", 0.25, dict(max_depth=1, n_estimators=500), [0, 1, 2]),
    ("xgb", "curated_nocount", 0.25, dict(max_depth=2, n_estimators=300), [0, 1, 2]),
    ("etmart", "curated_nocount", 0.25, dict(leaf=15, mf=0.3), [0, 1, 2]),
]

REGISTRY_BLEND = [
    ("coxen", "dom_nocount", 1, dict(alpha=0.03, l1_ratio=0.9), [None]),
    ("coxen", "noschedcore_dom", 1, dict(alpha=0.04, l1_ratio=0.9), [None]),
    ("xgb", "curated_nocount", 1, dict(max_depth=1, n_estimators=400), [0, 1, 2, 3, 4]),
    ("pairrank", "dom_nocount", 1, dict(l2=0.75), [None]),
    ("etmart", "dom_nocount", 1, dict(leaf=15, mf=0.3), [0, 1, 2]),
    ("kpair", "dom_nocount", 1, dict(g=0.3, l2=0.015), [None]),
]
