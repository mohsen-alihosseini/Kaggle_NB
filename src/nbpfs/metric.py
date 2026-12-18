"""Competition metric: domain-stratified Harrell's C-index.

Score = mean over STUDYTYPE strata of lifelines.utils.concordance_index(
    PROGRESSDAY, -prediction, PROGRESS).
Higher prediction = higher risk.
"""
import numpy as np
from lifelines.utils import concordance_index


def cindex(time, event, risk) -> float:
    return concordance_index(np.asarray(time), -np.asarray(risk), np.asarray(event))


def stratified_cindex(time, event, risk, strata) -> float:
    time, event, risk, strata = map(np.asarray, (time, event, risk, strata))
    scores = [cindex(time[strata == s], event[strata == s], risk[strata == s])
              for s in np.unique(strata)]
    return float(np.mean(scores))
