"""DPO on a tabular categorical policy with a fixed, positive reference.

The fitted coordinates are beta-scaled log-ratios up to prompt-specific
constants. Pairwise data identify differences only. A quadratic penalty
selects a finite representative even for disconnected or separable data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, log_softmax


def _positive_scalar(number, name):
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _matrix(values, shape=None):
    a = np.asarray(values, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("expected finite nonempty matrix")
    if shape is not None and a.shape != shape:
        raise ValueError("matrix shapes disagree")
    return a


def _reference(values):
    q = _matrix(values)
    if np.any(q <= 0) or not np.allclose(q.sum(axis=1), 1, atol=1e-10, rtol=0):
        raise ValueError(
            "every reference row must be a positive probability distribution"
        )
    return q


def log_policy(reference, scores, beta):
    """Exponential tilt. With true rewards as scores this is the exact oracle."""
    _positive_scalar(beta, "beta")
    q = _reference(reference)
    scores = _matrix(scores, q.shape)
    logits = np.log(q) + scores / beta
    if not np.isfinite(logits).all():
        raise ValueError("score scale exceeds float64 range")
    return log_softmax(logits, axis=1)


def value(reference, rewards, log_probabilities, beta):
    """Evaluate equal-weight mean utility across prompts, including the KL cost."""
    _positive_scalar(beta, "beta")
    q = _reference(reference)
    rewards = _matrix(rewards, q.shape)
    logp = _matrix(log_probabilities, q.shape)
    p = np.exp(logp)
    if not np.allclose(p.sum(axis=1), 1, atol=1e-10, rtol=0):
        raise ValueError("policy must be normalized")
    expected = float(np.sum(p * rewards, axis=1).mean())
    kl = float(np.sum(p * (logp - np.log(q)), axis=1).mean())
    return {"reward": expected, "kl_to_reference": kl, "utility": expected - beta * kl}


@dataclass(frozen=True)
class Comparisons:
    """One row per binomial count: prompt, left, right, left wins, total."""

    reference: np.ndarray
    counts: np.ndarray

    def __post_init__(self):
        q = _reference(self.reference).copy()
        counts = np.asarray(self.counts)
        if (
            counts.ndim != 2
            or counts.shape[1] != 5
            or len(counts) == 0
            or counts.dtype.kind not in "iu"
        ):
            raise ValueError("expected integer rows [prompt,left,right,wins,total]")
        if (counts < 0).any() or (counts > 2**53 - 1).any():
            raise ValueError("count and index values must lie in [0,2**53)")
        counts = counts.astype(np.int64, copy=True)
        prompts, left, right, wins, total = counts.T
        if (
            np.any(prompts >= q.shape[0])
            or np.any(left >= q.shape[1])
            or np.any(right >= q.shape[1])
        ):
            raise ValueError("comparison outside the reference matrix")
        if np.any(left == right) or np.any(wins > total) or np.any(total == 0):
            raise ValueError("invalid action pair or binomial counts")
        q.setflags(write=False)
        counts.setflags(write=False)
        object.__setattr__(self, "reference", q)
        object.__setattr__(self, "counts", counts)

    def loss_gradient(self, scores, flip_rate, penalty):
        """Return the summed penalized negative log likelihood and analytic gradient."""
        if not 0 <= flip_rate < 0.5:
            raise ValueError("flip_rate must lie in [0,0.5)")
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError("penalty must be nonnegative")
        s = _matrix(scores, self.reference.shape)
        prompts, left, right, wins, total = self.counts.T
        logit = s[prompts, left] - s[prompts, right]
        if flip_rate == 0:
            # Separate log-sigmoids avoid cancellation at extreme log-ratios.
            log_left, log_right = log_expit(logit), log_expit(-logit)
            derivative = total * expit(logit) - wins
        else:
            clean = expit(logit)
            scale = 1 - 2 * flip_rate
            observed = flip_rate + scale * clean
            complement = flip_rate + scale * expit(-logit)
            log_left, log_right = np.log(observed), np.log(complement)
            jac = scale * clean * expit(-logit)
            derivative = jac * ((total - wins) / complement - wins / observed)
        nll = -np.sum(wins * log_left + (total - wins) * log_right)
        grad = penalty * s
        # Add each occurrence, including parallel edges and shared endpoints.
        np.add.at(grad, (prompts, left), derivative)
        np.add.at(grad, (prompts, right), -derivative)
        return float(nll + 0.5 * penalty * np.sum(s * s)), grad


@dataclass(frozen=True)
class Fit:
    scores: np.ndarray
    log_probabilities: np.ndarray
    objective: float
    gradient_inf_norm: float
    iterations: int
    starts: int

    def as_dict(self):
        return {
            "scores": self.scores.tolist(),
            "policy": np.exp(self.log_probabilities).tolist(),
            "objective": self.objective,
            "gradient_inf_norm": self.gradient_inf_norm,
            "iterations": self.iterations,
            "starts": self.starts,
        }


def fit(data: Comparisons, beta=1.0, *, flip_rate=0.0, penalty=0.1):
    """Train directly on grouped comparisons. No oracle rewards are required.

    Positive noise can break convexity. Compare a cold start with a warm
    start from ordinary DPO and retain the best converged solution.
    """
    _positive_scalar(beta, "beta")
    _positive_scalar(penalty, "penalty")
    shape = data.reference.shape

    def objective(flat):
        value, gradient = data.loss_gradient(flat.reshape(shape), flip_rate, penalty)
        return value, gradient.ravel()

    origins = [np.zeros(data.reference.size)]
    if not 0 <= flip_rate < 0.5:
        raise ValueError("flip_rate must lie in [0,0.5)")
    if flip_rate > 0:
        origins.append(fit(data, beta, penalty=penalty).scores.ravel())
    valid = []
    for start in origins:
        result = minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            options={"gtol": 1e-8, "ftol": 1e-14, "maxiter": 500, "maxls": 50},
        )
        if result.success and np.isfinite(result.fun) and np.isfinite(result.jac).all():
            valid.append(result)
    if not valid:
        raise ArithmeticError("preference optimization failed to converge")
    best = min(valid, key=lambda opt: opt.fun)
    scores = best.x.reshape(shape)
    return Fit(
        scores,
        log_policy(data.reference, scores, beta),
        float(best.fun),
        float(np.max(np.abs(best.jac))),
        int(best.nit),
        len(origins),
    )
