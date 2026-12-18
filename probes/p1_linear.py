"""Probe 1: linear-only (does linear transfer better to the trial?)."""
BLEND = [
    ("coxen", "curated", 0.25, dict(alpha=0.03, l1_ratio=0.9), [None]),
    ("coxen", "noschedcore", 0.25, dict(alpha=0.04, l1_ratio=0.9), [None]),
    ("pairrank", "curated", 0.25, dict(l2=0.75), [None]),
    ("coxridge", "curated", 0.25, dict(l2=0.3), [None]),
]
