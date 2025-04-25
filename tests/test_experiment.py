import numpy as np

from preferencefit.experiment import experiment, sample


def test_labels_unchanged():
    x, y = sample(np.random.default_rng(9), 100, 1)
    z, t = sample(np.random.default_rng(9), 100, -1)
    assert np.array_equal(y, t)
    assert np.array_equal(x[:, 0], z[:, 0])
    assert np.corrcoef(z.T)[0, 1] < -0.9


def test_reversal_sensitivity():
    assert experiment()["reversed_gap_quantiles"][1] > 0
