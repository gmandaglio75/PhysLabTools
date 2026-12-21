"""Poisson and ODR fits: bias, coverage, goodness of fit and edge cases."""
import importlib.util
import sys

import numpy as np
import pytest

from physanalysis import Fit
from physanalysis.interval import profile_interval_from_fit

EDGES = np.linspace(0, 5, 26)
CENTERS = 0.5 * (EDGES[1:] + EDGES[:-1])


def decay(x, n, tau):
    """Expected events per bin for n decays, integrated over the bin."""
    half = 0.5 * (EDGES[1] - EDGES[0])
    return n * (np.exp(-(x - half) / tau) - np.exp(-(x + half) / tau))


def exponential(x, a, tau):
    return a * np.exp(-x / tau)


def line(x, a, b):
    return a * x + b


# --- Poisson ---------------------------------------------------------------

def test_poisson_low_counts_unbiased_with_correct_coverage():
    rng = np.random.default_rng(1)
    expected = decay(CENTERS, 40, 1.5)
    tau, covered = [], []
    for _ in range(400):
        fit = Fit(decay, CENTERS, rng.poisson(expected), p0=[40, 1.5],
                  method="poisson").run()
        tau.append(fit.parameters[1])
        covered.append(abs(fit.parameters[1] - 1.5) < fit.errors[1])
    assert np.median(tau) == pytest.approx(1.5, abs=0.08)
    assert np.mean(covered) == pytest.approx(0.683, abs=0.07)


def test_poisson_constant_matches_analytic_result():
    counts = np.array([0, 3, 1, 4, 0, 2, 5, 1])
    fit = Fit(lambda x, c: np.full_like(x, c), np.arange(8.0), counts,
              p0=[1.0], method="poisson").run()
    assert fit.parameters[0] == pytest.approx(counts.mean(), rel=1e-5)
    assert fit.errors[0] == pytest.approx(np.sqrt(counts.mean() / 8), rel=1e-3)
    assert fit.chi2 == pytest.approx(np.sum((counts - 2.0) ** 2 / 2.0), rel=1e-4)
    assert fit.ndf == 7


def test_poisson_agrees_with_chi2_at_high_counts():
    counts = np.random.default_rng(2).poisson(decay(CENTERS, 1e6, 1.5))
    poisson = Fit(decay, CENTERS, counts, p0=[8e5, 1.2], method="poisson").run()
    chi2 = Fit(decay, CENTERS, counts, yerr=np.sqrt(counts), p0=[8e5, 1.2]).run()
    np.testing.assert_allclose(poisson.parameters, chi2.parameters, rtol=1e-3)
    np.testing.assert_allclose(poisson.errors, chi2.errors, rtol=1e-2)


def test_poisson_is_independent_of_parameter_scale():
    counts = np.random.default_rng(3).poisson(decay(CENTERS, 200, 1.5))
    fit = Fit(decay, CENTERS, counts, p0=[150, 1.0], method="poisson").run()
    tiny = Fit(lambda x, n, tau: decay(x, n, tau * 1e12), CENTERS, counts,
               p0=[150, 1e-12], method="poisson").run()
    np.testing.assert_allclose(tiny.parameters * [1, 1e12], fit.parameters, rtol=1e-4)
    np.testing.assert_allclose(tiny.errors * [1, 1e12], fit.errors, rtol=1e-3)


def test_poisson_profile_interval_uses_the_likelihood():
    n = 3
    fit = Fit(lambda x, c: np.full_like(x, c), np.arange(3.0), [n, 0, 0],
              p0=[0.8], method="poisson").run()
    lower, upper = profile_interval_from_fit(fit, n_points=400)
    # Standard Delta(-ln L) = 1/2 interval for 3 observed events
    assert 3 * lower == pytest.approx(n - 1.416, abs=0.01)
    assert 3 * upper == pytest.approx(n + 2.080, abs=0.01)


def test_poisson_parameter_at_bound_warns():
    with pytest.warns(RuntimeWarning, match="errors are unavailable"):
        fit = Fit(lambda x, s, b: b + s * (x == 2), np.arange(6.0), [4, 5, 0, 6, 5, 4],
                  p0=[1.0, 4.0], bounds=([0, 0], [np.inf, np.inf]),
                  method="poisson").run()
    assert fit.parameters[0] == pytest.approx(0.0, abs=1e-3)
    assert fit.parameters[1] == pytest.approx(4.0, rel=1e-2)
    assert fit.errors is None
    assert "Poisson" in fit.report()


def test_poisson_input_validation():
    with pytest.raises(ValueError, match="non-negative counts"):
        Fit(line, [0, 1, 2], [1, -1, 2], p0=[1, 1], method="poisson")
    with pytest.raises(ValueError, match="does not use yerr"):
        Fit(line, [0, 1, 2], [1, 1, 2], yerr=[1, 1, 1], p0=[1, 1], method="poisson")
    with pytest.raises(ValueError, match="requires p0"):
        Fit(line, [0, 1, 2], [1, 1, 2], method="poisson").run()
    with pytest.raises(ValueError, match="positive expected counts"):
        Fit(line, [0, 1, 2], [1, 1, 2], p0=[-5, 1], method="poisson").run()


def test_empty_bins_in_chi2_fit_suggest_poisson():
    with pytest.raises(ValueError, match="method='poisson'"):
        Fit(line, [0, 1, 2], [1, 0, 2], yerr=[1, 0, 1.4], p0=[1, 1])


# --- ODR -------------------------------------------------------------------

# Only the installed libraries are tested; scipy.odr is being removed from SciPy.
ODR_BACKENDS = [name for name in ("odrpack", "scipy.odr")
                if importlib.util.find_spec(name) is not None]


@pytest.fixture(params=ODR_BACKENDS)
def odr_backend(request, monkeypatch):
    if request.param == "scipy.odr":
        monkeypatch.setitem(sys.modules, "odrpack", None)  # import fails
    return request.param


def test_odr_without_xerr_equals_chi2_fit(odr_backend):
    x = np.linspace(0.1, 5, 25)
    y = exponential(x, 20, 1.5) + np.random.default_rng(3).normal(0, 0.5, 25)
    settings = dict(yerr=np.full(25, 0.5), p0=[15, 1])
    for absolute in (True, False):
        odr = Fit(exponential, x, y, method="odr", absolute_sigma=absolute, **settings).run()
        chi2 = Fit(exponential, x, y, absolute_sigma=absolute, **settings).run()
        np.testing.assert_allclose(odr.parameters, chi2.parameters, rtol=1e-4)
        np.testing.assert_allclose(odr.errors, chi2.errors, rtol=1e-2)
        assert odr.chi2 == pytest.approx(chi2.chi2, rel=1e-4)


def test_odr_chi2_and_coverage_include_x_errors(odr_backend):
    rng = np.random.default_rng(4)
    x = np.linspace(0.1, 5, 25)
    chi2, covered = [], []
    for _ in range(200):
        y = exponential(x + rng.normal(0, 0.1, 25), 20, 1.5) + rng.normal(0, 0.5, 25)
        fit = Fit(exponential, x, y, xerr=np.full(25, 0.1), yerr=np.full(25, 0.5),
                  p0=[15, 1], method="odr").run()
        chi2.append(fit.reduced_chi2)
        covered.append(abs(fit.parameters[1] - 1.5) < fit.errors[1])
    assert np.mean(chi2) == pytest.approx(1.0, abs=0.1)
    assert np.mean(covered) == pytest.approx(0.683, abs=0.1)


def test_errors_with_a_polynomial_far_from_zero():
    # Far from x = 0 the two parameters of a straight line are correlated by
    # 0.9999: the errors must still come out, equal to those of the same fit
    # with x measured from the middle of the range
    from physanalysis import Histogram1D, gaus, pol1

    rng = np.random.default_rng(5)
    edges = np.arange(870.0, 991.0)
    x = edges[:-1] + 0.5
    expected = 48.2 - 0.0476 * x + 27 * np.exp(-0.5 * ((x - 908) / 17.5) ** 2)
    counts = rng.poisson(expected).astype(float)
    far = Histogram1D(counts=counts, edges=edges).Fit(
        gaus + pol1, p0=[27, 908, 17.5, 48.2, -0.0476])
    near = Histogram1D(counts=counts, edges=edges - 930).Fit(
        gaus + pol1, p0=[27, -22, 17.5, 4.0, -0.0476])
    assert far.errors is not None
    np.testing.assert_allclose(far.errors[:3], near.errors[:3], rtol=0.01)
    np.testing.assert_allclose(far.parameters[:3], near.parameters[:3] + [0, 930, 0], rtol=1e-4)


def test_likelihood_covariance_is_exactly_symmetric():
    # Inverting a Hessian whose entries span many orders of magnitude leaves
    # rounding asymmetries; FitStatistics refuses an asymmetric covariance.
    from physanalysis.fit import _likelihood_covariance

    rng = np.random.default_rng(3)
    n = 10
    basis = np.linalg.qr(rng.normal(size=(n, n)))[0]
    scales = np.logspace(-3, 3, n)
    hessian = basis @ np.diag(np.logspace(0, 6, n)) @ basis.T
    hessian = hessian / np.outer(scales, scales)
    center = rng.normal(size=n) * scales

    def nll(p):
        d = p - center
        return 0.5 * d @ hessian @ d

    for _ in range(5):
        start = center + 1e-9 * scales * rng.normal(size=n)
        covariance = _likelihood_covariance(nll, start, [(None, None)] * n)
        assert covariance is not None
        np.testing.assert_array_equal(covariance, covariance.T)
        center = rng.normal(size=n) * scales
