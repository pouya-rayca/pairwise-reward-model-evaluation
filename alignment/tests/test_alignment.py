import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit, logsumexp

from alignment import Comparisons, assess, fit, log_policy, support, value
from alignment.__main__ import main, train
from alignment.diagnostics import calibration
from alignment.study import DESIGNS, World, study


@pytest.fixture
def data():
    return Comparisons(
        [[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]],
        [[0, 0, 1, 1, 5], [0, 1, 0, 5, 7], [0, 0, 1, 4, 9], [1, 1, 2, 3, 3]],
    )


@pytest.mark.parametrize("rate", [0.0, 0.07, 0.4])
def test_gradient_matches_central_difference(data, rate):
    scores = np.array([[-0.2, 0.7, 1.3], [1.0, 0.3, -1.7]])

    def loss(s):
        return data.loss_gradient(s, rate, 0.37)[0]

    _, gradient = data.loss_gradient(scores, rate, 0.37)
    for index in np.ndindex(scores.shape):
        step = np.zeros_like(scores)
        step[index] = 1e-5
        numeric = (loss(scores + step) - loss(scores - step)) / 2e-5
        assert gradient[index] == pytest.approx(numeric, abs=1e-8)


@pytest.mark.parametrize("rate", [0.0, 0.2])
def test_analytic_pair_solution(rate):
    # At zero penalty the corrected empirical win probability is 0.8.
    observed = round(1000 * (rate + (1 - 2 * rate) * 0.8))
    data = Comparisons([[0.8, 0.2]], [[0, 0, 1, observed, 1000]])
    model = fit(data, 0.5, flip_rate=rate, penalty=1e-6)
    assert model.scores[0, 0] - model.scores[0, 1] == pytest.approx(np.log(4), abs=1e-6)
    assert np.exp(model.log_probabilities[0, 0]) == pytest.approx(64 / 65)
    assert model.gradient_inf_norm < 1e-5


@pytest.mark.parametrize("rate", [0, 0.2])
def test_orientation_and_parallel_edges(data, rate):
    counts = data.counts.copy()
    counts[:, [1, 2]] = counts[:, [2, 1]]
    counts[:, 3] = counts[:, 4] - counts[:, 3]
    rev = Comparisons(data.reference, counts)
    forward = fit(data, flip_rate=rate)
    reverse = fit(rev, flip_rate=rate)
    np.testing.assert_allclose(forward.scores, reverse.scores, atol=1e-6)
    assert forward.scores[0, 2] == 0
    assert np.isfinite(forward.log_probabilities).all()


def test_nonidentifiability_has_deployment_cost(data):
    first = np.zeros_like(data.reference)
    second = first.copy()
    second[0, 2] = 5
    for s in (first, second):
        assert data.loss_gradient(s, 0.1, 0)[0] == pytest.approx(24 * np.log(2))
    report = assess(data, second, first, 1)
    assert report["identified_excess_brier"] == 0
    assert report["unidentified_excess_brier"] > 0
    assert report["regret"] > 1
    assert support(data)["unidentified_offsets"] == 2


@pytest.mark.parametrize("beta", [0.01, 0.8, 5])
def test_log_partition_value_and_prompt_offsets(data, beta):
    q = data.reference
    rewards = np.array([[5.0, -4.0, -10.0], [2.0, -1.0, -3.0]])
    optimal = log_policy(q, rewards, beta)
    translated = log_policy(q, rewards + np.array([[12.0], [-5.0]]), beta)
    np.testing.assert_allclose(optimal, translated, atol=1e-10)
    expected = beta * logsumexp(np.log(q) + rewards / beta, axis=1).mean()
    assert value(q, rewards, optimal, beta)["utility"] == pytest.approx(expected)
    metrics = assess(data, rewards, rewards, beta)
    for key in ["excess_brier", "regret", "ece"]:
        assert metrics[key] == pytest.approx(0, abs=1e-12)


def test_log_space_extremes():
    data = Comparisons([[0.5, 0.5]], [[0, 0, 1, 0, 1]])
    for rate in [0, 0.2]:
        objective, grad = data.loss_gradient([[1000, -1000]], rate, 0)
        assert np.isfinite(grad).all()
        assert objective == pytest.approx(-np.log(rate) if rate else 2000)


def test_calibration_ties_and_winner_orientation():
    logits = np.array([0.0, -np.log(3), np.log(3)])
    truth = np.array([1.0, 0.1, 0.7])
    report = calibration(logits, truth, bins=1)
    assert report["expected_accuracy"] == pytest.approx((0.5 + 0.9 + 0.7) / 3)
    assert report["ece"] == pytest.approx(0.1 / 3)
    assert report["excess_brier"] == pytest.approx(
        np.mean((expit(logits) - truth) ** 2)
    )


@pytest.mark.parametrize(
    "row",
    [
        [0, 0, 1, 4, 3],
        [0, 1, 1, 0, 1],
        [-1, 0, 1, 0, 2],
        [0, 1, 2, 0, 2],
        [0, 0, 1, 1.5, 3],
        [0, 0, 1, 0, 0],
    ],
)
def test_reject_bad_count(row):
    with pytest.raises(ValueError):
        Comparisons([[0.5, 0.5]], [row])


@pytest.mark.parametrize(
    "args", [{"beta": 0}, {"penalty": 0}, {"flip_rate": 0.5}, {"flip_rate": -0.1}]
)
def test_invalid_training(data, args):
    with pytest.raises(ValueError):
        fit(data, **args)


def test_budget_and_identifiability():
    world = World.draw(np.random.default_rng(42))
    for design in DESIGNS:
        data = world.observe(design, 0.1)
        totals = np.bincount(data.counts[:, 0], weights=data.counts[:, 4])
        np.testing.assert_array_equal(totals, np.full(6, 300))
        assert support(data)["identified_pair_fraction"] == (
            0.4 if design == "disconnected" else 1
        )


def test_replicated_study():
    result = study(2, seed=93)
    assert result == study(2, seed=93)
    assert len(result["estimates"]) == 15
    for row in result["estimates"]:
        assert row["regret"]["mean"] >= 0
        assert ("regret_delta_vs_ordinary" in row) == (row["assumed_rate"] > 0)


def test_cli_excludes_rewards_from_training(capsys):
    path = Path(__file__).parents[1] / "example.json"
    main(["fit", str(path)])
    fitted = json.loads(capsys.readouterr().out)
    payload = json.loads(path.read_text())
    del payload["rewards"]
    del fitted["evaluation"]
    assert train(payload) == fitted


def test_bad_input_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["study", "--repeats", "1"])
    assert exc.value.code == 2
    assert "at least two" in capsys.readouterr().err
