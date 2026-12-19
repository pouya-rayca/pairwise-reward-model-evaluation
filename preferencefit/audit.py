"""Fit scaling and weights separately for each held-out prompt. Pool out-of-fold predictions in equal-width calibration bins and verify that swapping alternatives complements the predicted probability. Empty bins are omitted."""

import numpy as np
from scipy.special import expit

from .model import arrays, metrics, train


def audit(data, result):
    x, y, groups = arrays(data)
    n = data.get("bins", 5)
    if type(n) != int or not 1 <= n <= 100:
        raise ValueError("invalid bin count")
    if len(np.unique(groups)) < 2:
        return {"status": "need at least two prompts"}
    logits = np.empty_like(y)
    swapped = np.empty_like(y)
    for group in np.unique(groups):
        test = groups == group
        w, _ = train(x[~test], y[~test], data.get("penalty", 1))
        logits[test] = x[test] @ w
        swapped[test] = expit((-x[test]) @ w)
    p = expit(logits)
    labels = np.minimum((p * n).astype(int), n - 1)
    bins = []
    ece = 0.0
    for index in np.unique(labels):
        take = index == labels
        estimated = float(p[take].mean())
        observed = float(y[take].mean())
        ece += float(take.mean()) * abs(estimated - observed)
        bins.append(
            {
                "index": int(index),
                "mean_probability": estimated,
                "observed": observed,
                "count": int(take.sum()),
            }
        )
    return {
        "held_out": metrics(y, logits),
        "probability_left": p.tolist(),
        "calibration": bins,
        "ece": ece,
        "reversal_error": float(np.max(np.abs(p + swapped - 1))),
    }
