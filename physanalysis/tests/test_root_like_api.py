"""Function1D and the ROOT-named methods of Histogram1D."""
import sys

import numpy as np
import pytest
from scipy import stats

from physanalysis import (
    Fit, Function1D, Histogram1D, UnbinnedFit, breit_wigner, crystal_ball, expo,
    gaus, pol, pol0, pol1, pol2, profile_interval_from_fit,
)


def normal_histogram(n=5000, bins=50, seed=0, mean=5.0, sigma=0.5):
    data = np.random.default_rng(seed).normal(mean, sigma, n)
    return Histogram1D(data, bins=bins, range=(0, 10))


# --- ready-made functions ---------------------------------------------------

def test_function_shapes_match_scipy():
    x = np.linspace(-6, 6, 200)
    np.testing.assert_allclose(
        gaus(-6, 6, [2, 1, 0.7])(x),
        2 * stats.norm.pdf(x, 1, 0.7) / stats.norm.pdf(1, 1, 0.7))
    np.testing.assert_allclose(
        breit_wigner(-6, 6, [2, 1, 0.8])(x),
        2 * stats.cauchy.pdf(x, 1, 0.4) / stats.cauchy.pdf(1, 1, 0.4))
    np.testing.assert_allclose(
        crystal_ball(-6, 6, [2, 1, 0.7, 1.2, 3])(x),
        2 * stats.crystalball.pdf(x, 1.2, 3, 1, 0.7) / stats.crystalball.pdf(1, 1.2, 3, 1, 0.7),
        rtol=1e-10)
    np.testing.assert_allclose(expo(0, 1, [1, -2])(x), np.exp(1 - 2 * x))
    np.testing.assert_allclose(pol2(0, 1, [1, -2, 3])(x), 1 - 2 * x + 3 * x**2)


@pytest.mark.parametrize("kind, sample, expected", [
    (gaus, lambda r: r.normal(5, 0.5, 4000), {"Mean": 5, "Sigma": 0.5}),
    (expo, lambda r: r.exponential(2, 4000), {"Slope": -0.5}),
    (breit_wigner, lambda r: 5 + 0.3 * r.standard_cauchy(4000), {"Mean": 5, "Gamma": 0.6}),
    (pol1, lambda r: 10 * np.sqrt(r.random(4000)), {"p1": 4000 * 0.2 * 2 / 100}),
    (pol0, lambda r: 10 * r.random(4000), {"p0": 80}),
])
def test_fit_without_starting_values(kind, sample, expected):
    h = Histogram1D(sample(np.random.default_rng(1)), bins=50, range=(0, 10))
    fit = h.Fit(kind)
    for name, value in expected.items():
        error = fit.function.GetParError(name)
        assert abs(fit.function.GetParameter(name) - value) < 4 * error
    assert fit.p_value > 1e-3


def test_crystal_ball_fit():
    data = stats.crystalball.rvs(1.2, 3, loc=5, scale=0.5, size=20000, random_state=3)
    fit = Histogram1D(data, bins=100, range=(0, 8)).Fit(crystal_ball)
    pulls = (fit.parameters[1:] - [5, 0.5, 1.2, 3]) / fit.errors[1:]
    assert np.all(np.abs(pulls) < 4)


# --- fits ---------------------------------------------------------------------

def test_default_method_depends_on_weights():
    h = normal_histogram()
    assert h.Fit(gaus).method == "poisson"
    assert "Poisson likelihood" in h.Fit(gaus).report()
    chi2 = h.Fit(gaus, method="chi2")
    assert chi2.n_excluded == np.sum(h.counts == 0) > 0
    assert "without error excluded" in chi2.report()
    data = np.random.default_rng(2).normal(5, 0.5, 5000)
    weighted = Histogram1D(data, bins=50, range=(0, 10), weights=np.full(5000, 0.1))
    fit = weighted.Fit(gaus)
    assert "Method: chi-square" in fit.report()
    assert fit.parameters[0] == pytest.approx(0.1 * chi2.parameters[0], rel=0.1)


def test_bin_average_removes_the_bias_of_wide_bins():
    h = normal_histogram(200_000, bins=10, sigma=1.0)  # bins as wide as sigma
    fit = h.Fit(gaus)
    assert abs(fit.parameters[2] - 1.0) < 4 * fit.errors[2]
    at_centers = Fit(gaus(0, 10), h.centers, h.counts, p0=fit.parameters,
                     method="poisson").run()
    assert abs(at_centers.parameters[2] - 1.0) > 10 * at_centers.errors[2]


def test_fit_updates_the_function_but_not_the_ready_made_one():
    h = normal_histogram()
    f = gaus(4, 6)
    fit = h.Fit(f, 4, 6)
    assert fit.function is f
    np.testing.assert_array_equal(f.parameters, fit.parameters)
    np.testing.assert_allclose(f.errors, fit.errors)
    assert fit.x.min() >= 4 and fit.x.max() <= 6
    first, second = h.Fit(gaus), normal_histogram(mean=3).Fit(gaus)
    assert first.function is not second.function
    assert first.function.GetParameter("Mean") == pytest.approx(5, abs=0.05)


def test_number_of_events_from_signal_and_background():
    rng = np.random.default_rng(4)
    yields, errors = [], []
    for _ in range(100):
        data = np.concatenate([
            rng.normal(5, 0.3, rng.poisson(300)), 10 * rng.random(rng.poisson(1000))])
        h = Histogram1D(data, bins=50, range=(0, 10))
        fit = h.Fit(gaus + pol1, p0=[50, 5, 0.4, 20, 0])
        signal = fit.function.component("gaus")
        yields.append(signal.Integral() / 0.2)
        errors.append(signal.IntegralError() / 0.2)
    pulls = (np.array(yields) - 300) / errors
    assert abs(np.mean(pulls)) < 0.35
    assert np.std(pulls) == pytest.approx(1.0, abs=0.25)


def test_fixed_and_limited_parameters():
    h = normal_histogram()
    f = gaus(0, 10)
    f.FixParameter("Sigma", 0.6)
    fit = h.Fit(f)
    assert fit.parameters[2] == 0.6 and fit.errors[2] == 0
    assert fit.ndf == h.n_bins - 2
    assert "Sigma (fixed)" in fit.report()
    assert f.fixed == ["Sigma"]
    # The fixed parameter also stays constant in a likelihood scan
    lower, upper = profile_interval_from_fit(fit, 1)
    assert 0.5 * (upper - lower) == pytest.approx(fit.errors[1], rel=0.05)

    f.ReleaseParameter("Sigma").SetParLimits("Mean", 5.2, 6)
    with pytest.warns(RuntimeWarning):
        assert h.Fit(f).parameters[1] == pytest.approx(5.2, abs=1e-3)
    with pytest.raises(ValueError, match="Mean .* outside its limits"):
        h.Fit(f, p0=[100, 5, 1])


@pytest.mark.parametrize("method", ["chi2", "poisson", "odr"])
def test_fixed_parameters_in_fit(method):
    x = np.arange(20.0)
    y = 50 + 3 * x
    errors = None if method == "poisson" else np.ones(20)
    for fixed in (["b"], [1], 1):
        fit = Fit(lambda x, a, b: a * x + b, x, y, yerr=errors, p0=[2, 50],
                  method=method, parameter_names=["a", "b"], fixed=fixed).run()
        np.testing.assert_allclose(fit.parameters, [3, 50], rtol=1e-4)
        assert fit.errors[1] == 0 and fit.ndf == 19
    with pytest.raises(ValueError, match="Unknown parameter"):
        Fit(lambda x, a: a * x, x, y, p0=[1], parameter_names=["a"], fixed=["c"])
    with pytest.raises(ValueError, match="must be free"):
        Fit(lambda x, a: a * x, x, y, p0=[1], fixed=[0])


def test_python_function_and_errors():
    h = normal_histogram()

    def peak(x, n, mu, sigma):
        return n * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    fit = h.Fit(peak, p0=[500, 5.2, 0.6])
    assert fit.parameter_names == ["n", "mu", "sigma"]
    np.testing.assert_allclose(fit.parameters, h.Fit(gaus).parameters, rtol=1e-3)
    with pytest.raises(ValueError, match="Starting values"):
        h.Fit(peak)
    with pytest.raises(ValueError, match="Starting values"):
        h.Fit(gaus + pol1)
    with pytest.raises(ValueError, match="No bins"):
        h.Fit(gaus, 20, 30)
    with pytest.raises(ValueError, match="empty histogram"):
        Histogram1D(bins=10, range=(0, 1)).Fit(gaus)
    with pytest.raises(ValueError, match="method must be"):
        h.Fit(gaus, method="L")


# --- Function1D -----------------------------------------------------------------

def test_eval_integral_and_cumulative():
    f = gaus(-5, 5, [1 / np.sqrt(2 * np.pi), 0, 1])
    assert isinstance(f.Eval(0), float)
    assert f.Eval(np.zeros((2, 3))).shape == (2, 3)
    assert f.Integral(-1, 1) == pytest.approx(0.682689492, rel=1e-9)
    assert f.Integral(1, -1) == pytest.approx(-0.682689492, rel=1e-9)
    assert f.Integral(-np.inf, np.inf) == pytest.approx(1.0)
    assert f.GetCumulative().Eval(1) == pytest.approx(stats.norm.cdf(1), abs=1e-6)
    assert f.GetCumulative(normalize=True).Eval(5) == 1.0
    narrow = gaus(0, 1000, [1, 400.3, 0.5])
    assert narrow.Integral() == pytest.approx(0.5 * np.sqrt(2 * np.pi), rel=1e-6)
    assert Function1D(lambda x: 2, 0, 3).Integral() == pytest.approx(6)


def test_integral_error_of_a_constant():
    h = Histogram1D(10 * np.random.default_rng(5).random(1000), bins=20, range=(0, 10))
    f = h.Fit(pol0).function
    assert f.Integral() / 0.5 == pytest.approx(1000, rel=1e-4)
    assert f.IntegralError() / 0.5 == pytest.approx(np.sqrt(1000), rel=1e-2)


def test_function_random_numbers():
    f = gaus(0, 10, [1, 5, 0.5])
    assert isinstance(f.GetRandom(rng=1), float)
    rng = np.random.default_rng(1)
    sample = f.GetRandom(5000, rng=rng)
    assert stats.kstest(sample, stats.norm(5, 0.5).cdf).pvalue > 1e-3
    assert not np.array_equal(sample, f.GetRandom(5000, rng=rng))
    assert f.GetRandom(100, xmin=5, xmax=6, rng=1).min() >= 5


def test_function_parameters_and_sum():
    f = gaus(0, 10)
    with pytest.raises(RuntimeError, match="not set"):
        f.Eval(1)
    with pytest.raises(ValueError, match="needs 3"):
        f.SetParameters(1, 2)
    f.SetParameters(1, 2, 3).SetParameter("Mean", 4)
    assert f.GetParameter("Mean") == 4
    with pytest.raises(RuntimeError, match="fit the function"):
        f.GetParError("Mean")
    total = f + pol1(2, 20, [1, 0.5])
    assert (total.xmin, total.xmax) == (2, 10)
    assert total.Eval(5) == pytest.approx(f.Eval(5) + 3.5)
    assert total.bounds[0][2] == 0  # limits of Sigma are kept
    double = gaus + gaus
    assert len(set(double.parameter_names)) == 6
    assert pol(4)(0, 1).n_parameters == 5
    three = (total + gaus(0, 10, [7, 8, 9]))
    np.testing.assert_array_equal(three.component(1).parameters, [1, 0.5])
    np.testing.assert_array_equal(three.component(2).parameters, [7, 8, 9])
    with pytest.raises(ValueError, match="must appear once"):
        three.component("gaus")
    copy = f.copy().SetParameter("Mean", 9)
    assert f.GetParameter("Mean") == 4 and copy.GetParameter("Mean") == 9


def test_function_in_other_fits():
    data = np.random.default_rng(6).normal(5, 0.5, 2000)
    shape = Function1D(lambda x, mu, s: np.exp(-0.5 * ((x - mu) / s) ** 2), 0, 10)
    fit = UnbinnedFit(shape, data, p0=[4.8, 0.6], xmin=0, xmax=10).run()
    assert fit.parameters[0] == pytest.approx(data.mean(), abs=1e-3)


# --- other histogram methods -------------------------------------------------------

def test_histogram_integral_interpolate_and_cumulative():
    h = Histogram1D(counts=[2, 4, 6], edges=[0, 1, 2, 4])
    assert h.Integral() == 12
    assert h.Integral(1, 4) == 10
    assert h.Integral(0.5, 3) == pytest.approx(1 + 4 + 3)
    assert h.Integral(width=True) == pytest.approx(h.integral(width=True))
    assert h.Integral(-5, 50) == 12
    assert h.Interpolate(1.0) == 3 and h.Interpolate(-1) == 2
    np.testing.assert_array_equal(h.GetCumulative().counts, [2, 6, 12])
    np.testing.assert_array_equal(h.GetCumulative(forward=False).counts, [12, 10, 6])
    np.testing.assert_allclose(h.GetCumulative().errors, np.sqrt([2, 6, 12]))
    assert h.GetCumulative(normalize=True).counts[-1] == 1


def test_histogram_random_numbers():
    h = Histogram1D(counts=[1, 0, 3], edges=[0, 1, 2, 4])
    sample = h.GetRandom(20000, rng=1)
    assert not np.any((sample > 1) & (sample < 2))
    assert np.mean(sample < 1) == pytest.approx(0.25, abs=0.015)
    assert np.mean(sample[sample > 2]) == pytest.approx(3, abs=0.02)
    assert isinstance(h.GetRandom(), float)
    with pytest.raises(ValueError):
        Histogram1D(bins=3, range=(0, 1)).GetRandom()


# --- Draw ---------------------------------------------------------------------------

def test_draw_without_physcanvas_explains_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "physcanvas", None)
    with pytest.raises(ImportError, match="requires physcanvas"):
        normal_histogram().Draw()


@pytest.fixture
def plt(monkeypatch):
    pytest.importorskip("physcanvas")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot
    pyplot.close("all")
    yield pyplot
    pyplot.close("all")


def test_draw(plt):
    h = normal_histogram()
    ax = h.Draw("E", label="data")
    assert len(ax.lines) >= 1 and ax.get_legend() is not None
    assert gaus(0, 10, [100, 5, 1]).Draw("same") is ax
    assert h.Draw() is not ax
    assert h.Draw("HIST E same").containers
    ax = h.Draw()
    normal_histogram(seed=1).Draw("same")
    first, second = ax.patches
    assert first.get_edgecolor() != second.get_edgecolor()


def test_canvas_objects_accept_histogram_fits(plt):
    from physcanvas import Canvas, ConfidenceBand, Function
    from physcanvas.scan import ParameterScan
    fit = normal_histogram().Fit(gaus)
    with Canvas("test") as c:
        c.draw(Function.from_fit(fit))
        c.draw(ConfidenceBand.from_fit(fit))
        c.draw(ParameterScan.from_fit(fit, parameter=1, n_points=20))


def test_draw_shows_the_last_fit_until_the_histogram_changes(plt):
    h = normal_histogram()
    plain = len(h.Draw().lines)
    h.Fit(gaus, 4, 6)
    curve = h.Draw().lines[-1].get_xdata()
    assert (curve[0], curve[-1]) == (4, 6)
    assert len(h.Draw(fit=False).lines) == plain
    h.fill([5.0])
    assert len(h.Draw().lines) == plain


def test_draw_on_a_canvas(plt):
    from physcanvas import Canvas
    with Canvas("test") as c:
        assert normal_histogram().Draw("E", ax=c) is c.axes
        assert gaus(0, 10, [1, 5, 1]).Draw("same") is c.axes


# --- FillRandom ----------------------------------------------------------------

def test_fill_random_from_function_follows_it():
    h = Histogram1D([], bins=20, range=(2, 8))
    assert h.FillRandom(gaus(0, 10, [1, 5, 1]), 20000, rng=1) is h
    assert h.entries == 20000 and h.underflow == 0 and h.overflow == 0
    # Expected counts from SciPy, the Gaussian truncated to the histogram range
    cdf = stats.norm(5, 1).cdf(h.edges)
    expected = 20000 * np.diff(cdf) / (cdf[-1] - cdf[0])
    chi2 = np.sum((h.counts - expected) ** 2 / expected)
    assert stats.chi2(h.n_bins - 1).sf(chi2) > 1e-3


def test_fill_random_function_only_where_both_are_defined():
    h = Histogram1D([], bins=10, range=(0, 10))
    h.FillRandom(Function1D(lambda x, a: a + 0 * x, 4, 20, parameters=[1]), 1000, rng=2)
    assert h.entries == 1000 and h.Integral(0, 4) == 0
    with pytest.raises(ValueError, match="does not overlap"):
        h.FillRandom(gaus(20, 30, [1, 25, 1]), 10)


def test_fill_random_from_histogram_adds_to_contents():
    model = Histogram1D(stats.norm(5, 1).rvs(5000, random_state=3), bins=20, range=(0, 10))
    h = Histogram1D([5.0], bins=20, range=(0, 10))
    h.FillRandom(model, 3000, rng=4)
    assert h.entries == 3001
    assert abs(h.mean - model.mean) < 0.1


def test_fill_random_is_reproducible():
    a = Histogram1D([], bins=10, range=(0, 10)).FillRandom(gaus(0, 10, [1, 5, 2]), 500, rng=7)
    b = Histogram1D([], bins=10, range=(0, 10)).FillRandom(gaus(0, 10, [1, 5, 2]), 500, rng=7)
    np.testing.assert_array_equal(a.counts, b.counts)


@pytest.mark.parametrize("n", [0, -5, 2.5, True])
def test_fill_random_rejects_bad_n(n):
    with pytest.raises(ValueError, match="positive integer"):
        Histogram1D([], bins=10, range=(0, 10)).FillRandom(gaus(0, 10, [1, 5, 1]), n)


def test_fill_random_rejects_other_sources():
    with pytest.raises(TypeError, match="Function1D"):
        Histogram1D([], bins=10, range=(0, 10)).FillRandom([1, 2, 3], 10)


def test_exponential_of_a_polynomial():
    from physanalysis import expo_pol, relativistic_breit_wigner
    x = np.linspace(0, 4, 9)
    np.testing.assert_allclose(expo_pol(1)(0, 4, [3, -0.5])(x), expo(0, 4, [3, -0.5])(x))
    edges = np.linspace(0, 4, 81)
    truth = expo_pol(2)(0, 4, [6, -0.8, 0.1])
    fit = Histogram1D(counts=np.random.default_rng(1).poisson(truth(edges[:-1] + 0.025)),
                      edges=edges).Fit(expo_pol(2))
    assert np.all(np.abs(fit.parameters - [6, -0.8, 0.1]) < 4 * fit.errors)
    with pytest.raises(ValueError, match="degree"):
        expo_pol(-1)
    resonance = relativistic_breit_wigner(0.5, 1.1, [10, 0.775, 0.149])
    assert resonance.Eval(0.775) == pytest.approx(10)
    sample = resonance.GetRandom(20000, rng=2)
    fit = Histogram1D(sample, bins=60, range=(0.5, 1.1)).Fit(relativistic_breit_wigner)
    assert abs(fit.parameters[1] - 0.775) < 4 * fit.errors[1]
    assert abs(fit.parameters[2] - 0.149) < 4 * fit.errors[2]
