"""Probe T3: trial half of p8 (EN-Cox + pairwise + kernel rankers, domain feats); trial C = 2*LB - 0.5."""
MASK_STUDY = 2
BLEND = [
    ("coxen", "dom_nocount", 1, dict(alpha=0.03, l1_ratio=0.9), [None]),
    ("pairrank", "dom_nocount", 1, dict(l2=0.75), [None]),
    ("kpair", "dom_nocount", 1, dict(g=0.3, l2=0.015), [None]),
]
