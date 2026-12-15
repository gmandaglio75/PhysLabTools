"""Robustness of UnbinnedFit: bounded parameters and small parameter scales."""
import warnings

import numpy as np
import pytest

from physanalysis import UnbinnedFit


def gauss(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def signal_background(x, f, mu, sigma, tau):
    signal = gauss(x, mu, sigma) / (abs(sigma) * np.sqrt(2 * np.pi))
    background = np.exp(-x / tau) / (tau * (1 - np.exp(-10 / tau)))
    return f * signal + (1 - f) * background


def sample_signal_background(seed, n=2000):
    rng = np.random.default_rng(seed)
    n_signal = rng.binomial(n, 0.3)
    u = rng.random(n - n_signal)
    background = -4 * np.log(1 - u * (1 - np.exp(-10 / 4)))
    return np.concatenate([rng.normal(5, 0.4, n_signal), background])


@pytest.mark.parametrize("seed", range(8))
def test_bounded_fit_reaches_unbounded_minimum(seed):
    data = sample_signal_background(seed)
    free = UnbinnedFit(signal_background, data, p0=[0.3, 5, 0.4, 4], xmin=0, xmax=10).run()
    bounded = UnbinnedFit(
        signal_background, data, p0=[0.5, 3.5, 1.0, 2.0], xmin=0, xmax=10,
        bounds=[(0.001, 0.999), (0, 10), (0.05, 3), (0.5, 50)],
    ).run()
    assert bounded.result.success
    assert bounded.nll == pytest.approx(free.nll, abs=0.01)
    np.testing.assert_allclose(bounded.errors, free.errors, rtol=0.02)


@pytest.mark.parametrize("scale", [1e-12, 1e-5, 1.0, 1e6])
def test_errors_follow_parameter_scale(scale):
    data = np.random.default_rng(0).normal(2.0, 0.5, 1000) * scale
    fit = UnbinnedFit(
        gauss, data, p0=[1.8 * scale, 0.6 * scale], xmin=-3 * scale, xmax=7 * scale,
    ).run()
    sigma = np.std(data)
    expected = [sigma / np.sqrt(1000), sigma / np.sqrt(2000)]
    np.testing.assert_allclose(fit.errors, expected, rtol=0.03)


def test_errors_when_parameter_is_near_zero():
    data = np.random.default_rng(0).normal(0.0, 1.0, 1000)
    data -= data.mean()
    fit = UnbinnedFit(gauss, data, p0=[0.0, 1.2], xmin=-8, xmax=8).run()
    assert fit.errors[0] == pytest.approx(np.std(data) / np.sqrt(1000), rel=0.03)


def test_parameter_at_bound_warns_and_has_no_errors():
    data = np.random.default_rng(0).normal(2.0, 0.5, 1000)
    fit = UnbinnedFit(gauss, data, p0=[1.0, 0.6], xmin=-3, xmax=7,
                      bounds=[(0, 1.5), (0.1, 3)])
    with pytest.warns(RuntimeWarning, match="errors are unavailable"):
        fit.run()
    assert fit.parameters[0] == pytest.approx(1.5, abs=1e-3)
    assert fit.errors is None


def test_non_convergence_warns():
    data = np.random.default_rng(0).normal(2.0, 0.5, 200)
    fit = UnbinnedFit(gauss, data, p0=[1.0, 1.0], xmin=-3, xmax=7)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        fit.run(options={"maxiter": 2})


def test_good_fit_does_not_warn():
    data = np.random.default_rng(0).normal(2.0, 0.5, 1000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        UnbinnedFit(gauss, data, p0=[1.8, 0.6], xmin=-3, xmax=7,
                    bounds=[(0, None), (0.01, None)]).run()
