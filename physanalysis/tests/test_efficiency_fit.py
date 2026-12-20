"""Fits of efficiencies with the binomial likelihood, checked with toys."""
import warnings

import numpy as np
import pytest

from physanalysis import Efficiency, EfficiencyFit, Function1D, Histogram1D, sigmoid

EDGES = np.linspace(0, 5, 21)
CENTERS = 0.5 * (EDGES[1:] + EDGES[:-1])


def logistic(x, plateau, threshold, width):
    return plateau / (1 + np.exp(-(x - threshold) / width))


def efficiency(rng, plateau=0.95, threshold=2.0, width=0.3, n=40):
    passed = rng.binomial(n, logistic(CENTERS, plateau, threshold, width))
    return Efficiency(Histogram1D(counts=passed, edges=EDGES),
                      Histogram1D(counts=np.full(CENTERS.size, n), edges=EDGES))


def test_turn_on_curve_of_the_manual():
    # Bins with no and with all events passing are used as they are
    eff = efficiency(np.random.default_rng(6))
    assert np.any(eff.values == 0) and np.any(eff.values == 1)
    fit = eff.Fit(sigmoid)
    assert isinstance(fit, EfficiencyFit)
    assert np.all(np.abs(fit.parameters - [0.95, 2.0, 0.3]) < 3 * fit.errors)
    assert fit.function.parameters == pytest.approx(fit.parameters)
    assert "binomial likelihood" in fit.report()
    assert fit.ndf == 17


def test_errors_cover_the_true_values():
    rng = np.random.default_rng(1)
    fits = [efficiency(rng).Fit(sigmoid) for _ in range(150)]
    pulls = np.array([(fit.parameters - [0.95, 2.0, 0.3]) / fit.errors for fit in fits])
    assert np.all(np.abs(pulls.mean(axis=0)) < 0.3)
    # A plateau of 0.95 is a few errors from its limit at 1, where the
    # likelihood is no longer a parabola: its pulls are somewhat wider
    assert np.all(np.abs(pulls.std(axis=0) - 1) < [0.35, 0.15, 0.15])


def test_falling_curve():
    rng = np.random.default_rng(2)
    fit = efficiency(rng, plateau=0.8, threshold=3.0, width=-0.4).Fit(sigmoid)
    assert fit.parameters[2] < 0
    assert np.all(np.abs(fit.parameters - [0.8, 3.0, -0.4]) < 3 * fit.errors)


def test_plateau_at_one_is_fixed_there():
    rng = np.random.default_rng(6)
    eff = efficiency(rng, plateau=1.0)
    with pytest.warns(RuntimeWarning, match="Plateau reached the limit"):
        fit = eff.Fit(sigmoid)
    assert fit.at_limit == ["Plateau"]
    assert fit.parameters[0] == pytest.approx(1.0)
    assert fit.errors[0] == 0 and np.all(fit.errors[1:] > 0)
    assert np.all(np.abs(fit.parameters[1:] - [2.0, 0.3]) < 3 * fit.errors[1:])


def test_far_starting_values_and_own_functions():
    eff = efficiency(np.random.default_rng(4))
    best = eff.Fit(sigmoid).parameters
    np.testing.assert_allclose(eff.Fit(sigmoid, p0=[0.5, 4.5, 2.0]).parameters, best,
                               rtol=1e-3)
    own = eff.Fit(Function1D(logistic, 0, 5), p0=[0.9, 2, 0.5])
    np.testing.assert_allclose(own.parameters, best, rtol=1e-3)


def test_range_and_empty_bins():
    rng = np.random.default_rng(5)
    total = np.full(CENTERS.size, 40)
    total[-3:] = 0                                      # no events at all there
    passed = rng.binomial(total, logistic(CENTERS, 0.95, 2, 0.3))
    eff = Efficiency(Histogram1D(counts=passed, edges=EDGES),
                     Histogram1D(counts=total, edges=EDGES))
    assert eff.Fit(sigmoid).x.size == 17
    assert eff.Fit(sigmoid, 1, 4).x.size == 12


def test_guess_of_sigmoid():
    function = sigmoid(0, 5)
    plateau, threshold, width = function._guess(CENTERS, logistic(CENTERS, 0.9, 2, 0.3), None)
    assert plateau == pytest.approx(0.9, abs=0.02)
    assert threshold == pytest.approx(2, abs=0.1)
    assert width == pytest.approx(0.3, rel=0.3)
    assert function._guess(CENTERS, logistic(CENTERS, 0.9, 2, -0.3), None)[2] < 0


def test_fit_checks_its_arguments():
    eff = Efficiency(np.array([1, 2, 3]), np.array([4, 4, 4]))
    with pytest.raises(ValueError, match="histograms"):
        eff.Fit(sigmoid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        good = efficiency(np.random.default_rng(6))
    with pytest.raises(ValueError, match="two bins"):
        good.Fit(sigmoid, 0, 0.3)


def test_starting_values_outside_zero_and_one():
    eff = efficiency(np.random.default_rng(7))
    with pytest.raises(ValueError, match="between 0 and 1"):
        eff.Fit(Function1D(logistic, 0, 5), p0=[1.2, 2, 0.3])
