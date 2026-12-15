import numpy as np
import pytest

from physanalysis import binomial_interval, poisson_interval


def test_poisson_interval_zero_and_positive_counts():
    lower, upper = poisson_interval(np.array([0, 1, 10]))
    assert lower[0] == 0.0
    assert np.all(lower <= np.array([0, 1, 10]))
    assert np.all(upper >= np.array([0, 1, 10]))


@pytest.mark.parametrize("method", ["wilson", "clopper-pearson", "jeffreys"])
def test_binomial_intervals_are_physical(method):
    lower, upper = binomial_interval([0, 5, 10], [10, 10, 10], method=method)
    assert np.all((lower >= 0) & (lower <= 1))
    assert np.all((upper >= 0) & (upper <= 1))
    assert np.all(lower <= upper)


def test_binomial_zero_total_is_nan():
    lower, upper = binomial_interval([0], [0])
    assert np.isnan(lower[0]) and np.isnan(upper[0])


def test_binomial_rejects_passed_greater_than_total():
    with pytest.raises(ValueError):
        binomial_interval([11], [10])
