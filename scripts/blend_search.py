"""Greedy (Caruana) rank-blend selection over oof/panel.pkl, with an honest estimate.

Honest estimate: patients are split into two halves (several random splits); weights are chosen on
one half's OOF ranks and scored on the other half. The "full" blend is then selected on all patients.

usage: .venv/bin/python scripts/blend_search.py [--exclude m1 m2] [--steps 20]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from nbpfs.metric import cindex  # noqa: E402
from nbpfs.models import rank01  # noqa: E402


def score(P, idx, t, e):
    return np.mean([cindex(t[idx], e[idx], r[idx]) for r in P])


def greedy(members, idx, t, e, steps):
    names = list(members)
    counts = dict.fromkeys(names, 0)
    cur = None
    for _ in range(steps):
        best = None
        for n in names:
            k = sum(counts.values())
            cand = members[n] if cur is None else (cur * k + members[n]) / (k + 1)
            s = score(cand, idx, t, e)
            if best is None or s > best[0]:
                best = (s, n, cand)
        counts[best[1]] += 1
        cur = best[2]
    return {k: v for k, v in counts.items() if v}, cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--steps", type=int, default=20)
    a = ap.parse_args()
    st = pd.read_pickle(os.path.join(ROOT, "oof", "panel.pkl"))
    e, t, tl = st["e"], st["t"], st["tl"]
    names = [n for n in st["oof"] if n not in a.exclude and (not a.only or n in a.only)]
    M = {n: np.array([rank01(r) for r in st["oof"][n]]) for n in names}
    S = {}
    for n in names:  # rank stressed predictions within the trial-like subset so members share a scale
        s = np.full_like(st["stress"][n], np.nan)
        s[:, tl] = np.array([rank01(r[tl]) for r in st["stress"][n]])
        S[n] = s
    allidx = np.arange(len(e))
    print("member scores (all / trial-like stressed):")
    for n in names:
        ss = np.mean([cindex(t[tl], e[tl], r[tl]) for r in S[n]])
        print(f"  {n:12s} {score(M[n], allidx, t, e):.4f} / {ss:.4f}")

    rng = np.random.default_rng(0)
    honest, base = [], []
    for _ in range(5):
        perm = rng.permutation(len(e))
        A, B = perm[: len(e) // 2], perm[len(e) // 2:]
        for fit, ev in ((A, B), (B, A)):
            w, _ = greedy(M, fit, t, e, a.steps)
            blend = sum(M[n] * c for n, c in w.items()) / sum(w.values())
            honest.append(score(blend, ev, t, e))
            eq = np.mean([M[n] for n in names], axis=0)
            base.append(score(eq, ev, t, e))
    print(f"honest greedy-blend C {np.mean(honest):.4f}  vs equal-weight {np.mean(base):.4f}")

    w, cur = greedy(M, allidx, t, e, a.steps)
    tot = sum(w.values())
    stressed = sum(S[n] * c for n, c in w.items()) / tot
    print("selected weights:", {k: round(v / tot, 3) for k, v in w.items()})
    print(f"in-sample C {score(cur, allidx, t, e):.4f} | trial-like stressed "
          f"{np.mean([cindex(t[tl], e[tl], r[tl]) for r in stressed]):.4f}")


if __name__ == "__main__":
    main()
