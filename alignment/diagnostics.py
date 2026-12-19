"""Graph identifiability and clean population metrics."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, log_expit

from .core import Comparisons, log_policy, value


def support(data: Comparisons):
    """Observed connectivity identifies contrasts independently per prompt."""
    n, m = data.reference.shape
    graph = [[set() for _ in range(m)] for _ in range(n)]
    for p, a, b, _, _ in data.counts:
        graph[p][a].add(int(b))
        graph[p][b].add(int(a))
    components = []
    identified = 0
    nullity = 0
    for adj in graph:
        groups = []
        unseen = set(range(m))
        while unseen:
            root = min(unseen)
            unseen.remove(root)
            stack = [root]
            group = []
            while stack:
                node = stack.pop()
                group.append(node)
                neighbors = adj[node] & unseen
                unseen.difference_update(neighbors)
                stack.extend(neighbors)
            identified += len(group) * (len(group) - 1) // 2
            groups.append(sorted(group))
        components.append(groups)
        nullity += len(groups) - 1
    return {
        "components": components,
        "unidentified_offsets": nullity,
        "identified_pair_fraction": identified / (n * m * (m - 1) // 2),
    }


def calibration(logits, truth, bins=10):
    """Reliability under clean stochastic preferences folded by predicted winner."""
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    scores = np.asarray(logits, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if (
        scores.shape != truth.shape
        or not scores.size
        or not np.isfinite(scores).all()
        or not np.isfinite(truth).all()
        or np.any(truth < 0)
        or np.any(truth > 1)
    ):
        raise ValueError("expected aligned logits and probabilities")
    p = expit(scores)
    cross_entropy = -np.mean(
        truth * log_expit(scores) + (1 - truth) * log_expit(-scores)
    )
    # Fold by predicted winner. Ties are random decisions, hence 50% accuracy.
    conf = np.maximum(p, 1 - p)
    actual = np.where(scores == 0, 0.5, np.where(scores > 0, truth, 1 - truth))
    ix = np.clip(np.floor(2 * bins * (conf - 0.5)).astype(int), 0, bins - 1)
    curve = []
    ece = 0.0
    for index in np.unique(ix):
        chosen = ix == index
        mean_conf = float(conf[chosen].mean())
        mean_acc = float(actual[chosen].mean())
        curve.append(
            {
                "index": int(index),
                "count": int(chosen.sum()),
                "confidence": mean_conf,
                "accuracy": mean_acc,
            }
        )
        ece += float(chosen.mean()) * abs(mean_conf - mean_acc)
    return {
        "expected_log_loss": float(cross_entropy),
        "excess_brier": float(np.mean((p - truth) ** 2)),
        "expected_accuracy": float(actual.mean()),
        "ece": ece,
        "reliability": curve,
    }


def assess(data: Comparisons, rewards, scores, beta):
    """Exact finite-action deployment utility and pairwise calibration."""
    q = data.reference
    logp = log_policy(q, scores, beta)
    optimum = log_policy(q, rewards, beta)
    current = value(q, rewards, logp, beta)
    true_value = value(q, rewards, optimum, beta)
    gap = true_value["utility"] - current["utility"]
    independent = beta * float(np.sum(np.exp(logp) * (logp - optimum), axis=1).mean())
    if not np.isclose(gap, independent, rtol=1e-8, atol=1e-9):
        raise ArithmeticError("KL regret identity failed")
    actions = q.shape[1]
    a, b = np.triu_indices(actions, k=1)
    inferred = np.asarray(
        scores, dtype=float
    )  # Preserve exact ties across reference masses.
    rewards = np.asarray(rewards, dtype=float)
    truth = expit(rewards[:, a] - rewards[:, b])
    logits = inferred[:, a] - inferred[:, b]
    metrics = calibration(logits, truth)
    components = support(data)["components"]
    membership = np.empty_like(q, dtype=int)
    for i, groups in enumerate(components):
        for label, group in enumerate(groups):
            membership[i, group] = label
    same = membership[:, a] == membership[:, b]
    error = (expit(logits) - truth) ** 2
    for label, mask in [("identified", same), ("unidentified", ~same)]:
        metrics[label + "_excess_brier"] = (
            float(error[mask].mean()) if mask.any() else None
        )
    return {
        **current,
        "oracle_utility": true_value["utility"],
        "regret": gap,
        **metrics,
    }
