"""Probe 8: clinical rankers only (EN-Cox, pairwise logistic, poly-2 kernel ranker) on curated + domain features."""
BLEND = [
    ("coxen", "dom_nocount", 1, dict(alpha=0.03, l1_ratio=0.9), [None]),
    ("pairrank", "dom_nocount", 1, dict(l2=0.75), [None]),
    ("kpair", "dom_nocount", 1, dict(g=0.3, l2=0.015), [None]),
]
