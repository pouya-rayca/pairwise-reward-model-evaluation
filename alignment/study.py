"""Common random numbers for equal-budget comparisons across support regimes."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from .core import Comparisons, fit
from .diagnostics import assess, support

DESIGNS = ("disconnected", "bridge", "complete")
RATES = (0.0, 0.1, 0.25)
METRICS = (
    "regret",
    "kl_to_reference",
    "expected_accuracy",
    "ece",
    "excess_brier",
    "expected_log_loss",
)
LEFT, RIGHT = np.triu_indices(6, k=1)


@dataclass(frozen=True)
class World:
    reference: np.ndarray
    rewards: np.ndarray
    clean_labels: np.ndarray
    flip_draws: np.ndarray

    @classmethod
    def draw(cls, rng):
        reference = softmax(rng.normal(size=(6, 6)), axis=1)
        local = rng.normal(scale=0.6, size=(6, 2, 3))
        local -= local.mean(axis=2, keepdims=True)
        offsets = rng.choice([-1.2, 1.2], size=(6, 1, 1)) * np.array([[[1], [-1]]])
        rewards = (local + offsets).reshape(6, 6)
        probabilities = expit(rewards[:, LEFT] - rewards[:, RIGHT])
        clean = rng.random((6, 15, 50)) < probabilities[:, :, None]
        return cls(reference, rewards, clean, rng.random(clean.shape))

    def observe(self, design, rate):
        if not 0 <= rate < 0.5:
            raise ValueError("flip probability outside [0,0.5)")
        within = LEFT // 3 == RIGHT // 3
        bridge = (LEFT == 2) & (RIGHT == 3)
        if design == "complete":
            budget = np.full(15, 20)
        elif design == "bridge":
            budget = 49 * within + 6 * bridge
        elif design == "disconnected":
            budget = 50 * within
        else:
            raise ValueError(f"unknown design {design}")
        labels = self.clean_labels ^ (self.flip_draws < rate)
        wins = (labels & (np.arange(50) < budget[:, None])).sum(axis=-1)
        prompts, edge = np.nonzero(np.broadcast_to(budget, wins.shape))
        counts = np.column_stack(
            (prompts, LEFT[edge], RIGHT[edge], wins[prompts, edge], budget[edge])
        )
        return Comparisons(self.reference, counts)


def _summary(values):
    samples = np.asarray(values)
    return {
        "mean": float(samples.mean()),
        "mc_se": float(samples.std(ddof=1) / np.sqrt(len(samples))),
    }


def study(repeats=24, seed=715, beta=0.8, penalty=0.1):
    """Report mean and Monte Carlo standard error across independent worlds."""
    if type(repeats) is not int or repeats < 2:
        raise ValueError("repeats must be at least two")
    samples = {}
    coverage = {}
    max_gradient = 0.0
    for child in np.random.SeedSequence(seed).spawn(repeats):
        world = World.draw(np.random.default_rng(child))
        for design in DESIGNS:
            for rate in RATES:
                data = world.observe(design, rate)
                coverage[design] = support(data)["identified_pair_fraction"]
                for correction in (0.0, rate) if rate else (0.0,):
                    model = fit(data, beta, flip_rate=correction, penalty=penalty)
                    max_gradient = max(max_gradient, model.gradient_inf_norm)
                    metrics = assess(data, world.rewards, model.scores, beta)
                    bucket = samples.setdefault((design, rate, correction), [])
                    bucket.append({key: metrics[key] for key in METRICS})
    estimates = []
    for (design, rate, correction), rows in samples.items():
        stats = {key: _summary([row[key] for row in rows]) for key in METRICS}
        if correction:
            baseline = samples[design, rate, 0.0]
            stats["regret_delta_vs_ordinary"] = _summary(
                [r["regret"] - b["regret"] for r, b in zip(rows, baseline, strict=True)]
            )
        estimates.append(
            {"design": design, "flip_rate": rate, "assumed_rate": correction, **stats}
        )
    return {
        "seed": seed,
        "repeats": repeats,
        "beta": beta,
        "penalty": penalty,
        "max_gradient_inf_norm": max_gradient,
        "identified_pair_fraction": coverage,
        "estimates": estimates,
    }
