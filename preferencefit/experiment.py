"""Stress test reward learning under a reversed verbosity shortcut."""

import json

import numpy as np
from scipy.special import expit

from .model import metrics, train


def sample(rng, n, sign):
    quality = rng.normal(size=n)
    length = sign * quality + rng.normal(scale=0.08, size=n)
    votes = rng.binomial(1, expit(2 * quality))
    return np.column_stack([quality, length]), votes


def experiment():
    rng = np.random.default_rng(24)
    scores = []
    for _ in range(50):
        x, y = sample(rng, 120, 1)
        both, _ = train(x, y, 3)
        quality, _ = train(x[:, :1], y, 3)
        row = []
        for sign in [1, -1]:
            z, v = sample(rng, 500, sign)
            for logits in [z @ both, z[:, :1] @ quality]:
                row.append(metrics(v, logits)["log_loss"])
        scores.append(row)
    samples = np.asarray(scores)
    gap = samples[:, 2] - samples[:, 3]
    return {
        "mean_log_loss": dict(
            zip(
                ["same_full", "same_quality", "reversed_full", "reversed_quality"],
                samples.mean(0).tolist(),
            )
        ),
        "reversed_gap_quantiles": np.quantile(gap, [0.05, 0.5, 0.95]).tolist(),
        "replicates": len(scores),
    }


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True, allow_nan=False, indent=2))
