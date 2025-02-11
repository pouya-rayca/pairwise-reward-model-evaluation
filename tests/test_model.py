import numpy as np
import pytest

from preferencefit.model import loss_grad, metrics, train


def test_gradient():
    x = np.array([[0.2, 2], [3, 4], [-1, 1]])
    y = np.array([1.0, 0, 0.5])
    w = np.array([0.3, 0.5])
    _, g = loss_grad(w, x, y, 1)
    for e in np.eye(2):
        vals = [loss_grad(w + t * e, x, y, 1)[0] for t in (1e-5, -1e-5)]
        assert (vals[0] - vals[1]) / 2e-5 == pytest.approx(g @ e)


def test_null_feature():
    w, _ = train(np.array([[1.0, 0], [-1.0, 0]]), np.array([1, 0]), 1)
    assert w[1] == 0 and w[0] > 0


def test_ties():
    assert metrics(np.array([0.5]), np.array([0.0]))["accuracy"] is None


@pytest.mark.parametrize("bad", [0, -1, np.nan])
def test_penalty(bad):
    with pytest.raises(ValueError):
        train(np.eye(2), np.ones(2), bad)
