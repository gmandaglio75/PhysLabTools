import numpy as np
import pytest

from physanalysis import Fit, FitStatistics


def line(x, a, b):
    return a * x + b


@pytest.fixture
def linear_data():
    x = np.linspace(0, 5, 20)
    dy = np.full_like(x, 0.2)
    y = line(x, 2.0, 1.0) + np.array([
        0.02, -0.08, 0.04, 0.05, -0.03, 0.11, -0.09, 0.01, 0.02, -0.04,
        0.03, 0.00, -0.02, 0.07, -0.05, 0.01, 0.04, -0.06, 0.03, -0.01,
    ])
    return x, y, dy


def test_curve_fit_interface(linear_data):
    x, y, dy = linear_data
    fit = Fit(line, x, y, yerr=dy, p0=[1, 0], parameter_names=["a", "b"]).run()
    assert np.allclose(fit.parameters, [2, 1], atol=0.1)
    assert fit.ndf == len(x) - 2
    assert fit.chi2 >= 0
    assert 0 <= fit.p_value <= 1
    assert "Parameters" in fit.report()


def test_odr_interface(linear_data):
    x, y, dy = linear_data
    dx = np.full_like(x, 0.05)
    fit = Fit(line, x, y, xerr=dx, yerr=dy, p0=[1, 0], method="odr").run()
    assert np.allclose(fit.parameters, [2, 1], atol=0.1)


def test_fitstatistics_numerical_jacobian_and_covariance():
    x = np.linspace(0, 4, 5)
    parameters = np.array([2.0, 1.0])
    y = line(x, *parameters)
    pcov = np.array([[0.04, -0.01], [-0.01, 0.09]])
    stats = FitStatistics(
        x, y, line, parameters,
        data_errors=np.full(5, 0.2),
        parameter_covariance=pcov,
    )
    assert np.allclose(stats.jacobian[:, 0], x, atol=1e-6)
    assert np.allclose(stats.jacobian[:, 1], 1, atol=1e-6)
    expected_variance = x*x*0.04 + 0.09 + 2*x*(-0.01)
    assert np.allclose(stats.prediction_errors**2, expected_variance, atol=1e-6)
    assert np.allclose(np.diag(stats.parameter_correlation), 1)


def test_fitstatistics_confidence_band_and_chi2_contributions(linear_data):
    x, y, dy = linear_data
    fit = Fit(line, x, y, yerr=dy, p0=[1, 0]).run()
    xx = np.linspace(-1, 6, 100)
    xb, expected, lower, upper = fit.confidence_band(xx, level=0.95)
    assert xb.shape == expected.shape == lower.shape == upper.shape == (100,)
    assert np.all(lower <= expected)
    assert np.all(expected <= upper)
    contributions = fit.statistics.chi2_contributions()
    assert contributions.sum() == pytest.approx(fit.chi2)


def test_correlated_data_chi2_and_decorrelated_pulls():
    x = np.arange(4.0)
    y = line(x, 2, 1) + [0.1, -0.1, 0.05, 0.0]
    covariance = np.full((4, 4), 0.002)
    np.fill_diagonal(covariance, 0.04)
    stats = FitStatistics(x, y, line, [2, 1], data_covariance=covariance)
    pulls = stats.pulls(decorrelated=True)
    assert np.sum(pulls**2) == pytest.approx(stats.chi2())
