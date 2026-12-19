"""Preference training with stable loss, analytic gradients and curvature."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def arrays(data):
    names = data["features"]
    records = data["comparisons"]
    if not names or len(set(names)) != len(names) or not records:
        raise ValueError("need unique features and records")
    a, b = [np.array([r[k] for r in records], float) for k in ("left", "right")]
    y = np.array([r["label"] for r in records], float)
    groups = np.array([r["prompt"] for r in records])
    if (
        a.shape != b.shape
        or a.shape != (len(records), len(names))
        or not np.isfinite(a - b).all()
    ):
        raise ValueError("invalid features")
    if (
        y.shape != (len(records),)
        or not np.isin(y, [0, 0.5, 1]).all()
        or groups.ndim != 1
    ):
        raise ValueError("invalid comparison")
    return a - b, y, groups


def loss_grad(w, x, y, penalty):
    logits = x @ w
    value = np.sum(np.logaddexp(0, logits) - y * logits) + 0.5 * penalty * (w @ w)
    return value, x.T @ (expit(logits) - y) + penalty * w


def train(x, y, penalty):
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("positive regularization required")
    scale = np.sqrt(np.mean(x * x, axis=0))
    scale[scale == 0] = 1
    z = x / scale
    fit = minimize(
        loss_grad,
        np.zeros(z.shape[1]),
        args=(z, y, penalty),
        jac=True,
        method="L-BFGS-B",
    )
    if not fit.success:
        raise ValueError("fit failed")
    p = expit(z @ fit.x)
    h = (z.T * (p * (1 - p))) @ z + np.eye(len(scale)) * penalty
    se = np.sqrt(np.diag(np.linalg.inv(h))) / scale
    return fit.x / scale, se


def metrics(y, logits):
    p = expit(logits)
    decided = y != 0.5
    accuracy = np.where(logits == 0, 0.5, (logits > 0) == y)
    return {
        "log_loss": float(np.mean(np.logaddexp(0, logits) - y * logits)),
        "brier": float(np.mean((p - y) ** 2)),
        "accuracy": float(accuracy[decided].mean()) if decided.any() else None,
    }


def analyze(data):
    x, y, g = arrays(data)
    w, se = train(x, y, data.get("penalty", 1))
    return {
        "weights": dict(zip(data["features"], w.tolist())),
        "local_sd": se.tolist(),
        "training": metrics(y, x @ w),
        "groups": len(np.unique(g)),
        "probability_left": expit(x @ w).tolist(),
    }
