"""Graph1D: measured points with the ROOT-named methods."""
import numpy as np
import pytest
from scipy import stats

from physanalysis import (
    Function1D, Graph1D, GraphFit, expo, gaus, pol1, pol2, profile_interval_from_fit,
)

# Pearson's data with York's weights, a standard test of fits with errors on
# both axes. Solution: York et al., Am. J. Phys. 72, 367 (2004).
PEARSON = Graph1D(
    [0.0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4],
    [5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5],
    xerr=1 / np.sqrt([1000, 1000, 500, 800, 200, 80, 60, 20, 1.8, 1]),
    yerr=1 / np.sqrt([1, 1.8, 4, 8, 20, 20, 70, 70, 100, 500]),
)


def line_points(n=12, seed=0, sigma=0.5):
    x = np.linspace(0, 10, n)
    return x, 2 * x + 1 + np.random.default_rng(seed).normal(0, sigma, n)


# --- construction -------------------------------------------------------------

def test_data_are_copied_and_errors_broadcast():
    x = np.array([0.0, 1.0])
    g = Graph1D(x, [1, 2], yerr=0.5)
    x[0] = 9
    assert g.x[0] == 0 and len(g) == g.n_points == 2
    np.testing.assert_array_equal(g.yerr, [0.5, 0.5])
    assert g.xerr is None and "2 points" in repr(g)
    copy = g.copy()
    copy.y[0] = 7
    assert g.y[0] == 1


@pytest.mark.parametrize("args, kwargs", [
    (([], []), {}), (([1, 2], [1]), {}), (([1, np.nan], [1, 2]), {}),
    (([1, 2], [1, 2]), {"yerr": -1}), (([1, 2], [1, 2]), {"xerr": [1, 2, 3]}),
])
def test_invalid_data(args, kwargs):
    with pytest.raises(ValueError):
        Graph1D(*args, **kwargs)


# --- fits ---------------------------------------------------------------------

def test_fit_matches_weighted_linear_regression():
    x, y = line_points()
    yerr = np.linspace(0.3, 0.8, x.size)
    fit = Graph1D(x, y, yerr=yerr).Fit(pol1)
    A = np.column_stack([np.ones_like(x), x]) / yerr[:, None]
    covariance = np.linalg.inv(A.T @ A)
    np.testing.assert_allclose(fit.parameters, covariance @ A.T @ (y / yerr), rtol=1e-6)
    np.testing.assert_allclose(fit.covariance, covariance, rtol=1e-5)
    assert isinstance(fit, GraphFit) and fit.ndf == x.size - 2


def test_fit_without_errors_matches_linregress():
    x, y = line_points()
    fit = Graph1D(x, y).Fit(pol1)
    expected = stats.linregress(x, y)
    np.testing.assert_allclose(fit.parameters, [expected.intercept, expected.slope], rtol=1e-6)
    np.testing.assert_allclose(fit.errors, [expected.intercept_stderr, expected.stderr], rtol=1e-5)
    assert fit.chi2 == pytest.approx(fit.ndf)
    assert "scatter" in fit.report()
    low, high = profile_interval_from_fit(fit, parameter=1)
    assert (high - low) / 2 == pytest.approx(expected.stderr, rel=1e-2)


def test_fit_with_errors_on_both_axes_matches_york():
    fit = PEARSON.Fit(pol1)
    assert fit.method == "odr"
    np.testing.assert_allclose(fit.parameters, [5.4799, -0.4805], atol=2e-4)
    np.testing.assert_allclose(fit.errors, [0.295, 0.058], rtol=0.03)
    assert fit.chi2 == pytest.approx(11.866, abs=2e-3)
    without_x = PEARSON.Fit(pol1, method="chi2")
    np.testing.assert_allclose(without_x.parameters, [6.1001, -0.6108], atol=2e-4)


@pytest.mark.parametrize("xerr", [None, 0.02])
def test_automatic_starting_values(xerr):
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0, 10, 60))  # uneven spacing
    for function, true in [(gaus, [50, 6, 0.8]), (expo, [4, -0.4]), (pol2, [-3, 1, -0.2])]:
        y = function(0, 10, true).Eval(x) + rng.normal(0, 0.5, x.size)
        fit = Graph1D(x, y, yerr=0.5, xerr=xerr).Fit(function)
        assert np.all(np.abs(fit.parameters - true) < 4.5 * fit.errors), function
        assert fit.p_value > 1e-3


def test_fit_range_fixed_parameters_and_function_update():
    x, y = line_points()
    g = Graph1D(x, y, yerr=0.5, xerr=0.1)
    f = pol1(0, 10)
    f.FixParameter("p0", 1.0)
    fit = g.Fit(f, 2, 8)
    assert fit.range == (2, 8) and fit.x.min() >= 2 and fit.x.max() <= 8
    assert f.GetParameter("p0") == 1.0 and fit.errors[0] == 0
    assert f.GetParError("p1") == fit.errors[1] > 0


def test_python_function_needs_starting_values():
    x, y = line_points()
    g = Graph1D(x, y, yerr=0.5)
    with pytest.raises(ValueError, match="p0"):
        g.Fit(lambda x, a, b: a * x + b)
    fit = g.Fit(lambda x, a, b: a * x + b, p0=[1, 0])
    np.testing.assert_allclose(fit.parameters[::-1], g.Fit(pol1).parameters, rtol=1e-5)


def test_limits_are_never_silently_ignored():
    x, y = line_points()
    f = pol1(0, 10)
    f.SetParLimits("p1", 0, 1.5)
    assert Graph1D(x, y, yerr=0.5).Fit(f, method="chi2").parameters[1] <= 1.5
    with pytest.raises(RuntimeError, match="limits"):
        Graph1D(x, y, yerr=0.5, xerr=0.1).Fit(f)


@pytest.mark.parametrize("kwargs, options, message", [
    ({"xerr": 0.1}, {}, "yerr"),
    ({"yerr": 0}, {}, "positive yerr"),
    ({"yerr": 1, "xerr": [0.1, 0, 0.1]}, {}, "positive xerr"),
    ({"yerr": 1}, {"method": "odr"}, "positive xerr"),
    ({"yerr": 1}, {"method": "poisson"}, "method"),
    ({"yerr": 1}, {"xmin": 0.5}, "At least 3 points"),
])
def test_unusable_fits_are_explained(kwargs, options, message):
    with pytest.raises(ValueError, match=message):
        Graph1D([0, 1, 2], [1, 3, 4], **kwargs).Fit(pol1, **options)


def test_exact_points():
    fit = Graph1D([0, 1, 2, 3], [1, 3, 5, 7]).Fit(pol1)
    np.testing.assert_allclose(fit.parameters, [1, 2], atol=1e-8)


@pytest.mark.parametrize("xerr", [None, 0.2])
def test_pulls_of_repeated_experiments(xerr):
    rng = np.random.default_rng(5)
    x = np.linspace(0, 10, 15)
    pulls = []
    for _ in range(400):
        measured = x if xerr is None else rng.normal(x, xerr)
        fit = Graph1D(measured, rng.normal(2 * x + 1, 0.5), yerr=0.5, xerr=xerr).Fit(pol1)
        pulls.append((fit.parameters - [1, 2]) / fit.errors)
    assert np.all(np.abs(np.mean(pulls, axis=0)) < 0.2)
    assert np.all(np.abs(np.std(pulls, axis=0) - 1) < 0.15)


# --- line through the points --------------------------------------------------

def test_eval_interpolates_and_extrapolates():
    g = Graph1D([3, 0, 1], [0, 1, 2])  # not sorted
    assert isinstance(g.Eval(0.5), float)
    np.testing.assert_allclose(g.Eval([0, 0.5, 2, 3]), [1, 1.5, 1, 0])
    np.testing.assert_allclose(g.Interpolate([-1, 4]), [0, -1])
    assert Graph1D([1], [5]).Eval(3) == 5
    assert Graph1D([0, 1, 1, 2], [0, 1, 3, 2]).Eval(1) == 2  # mean at equal x


def test_integral():
    g = Graph1D([3, 0, 1], [0, 1, 2])
    assert g.Integral() == pytest.approx(1.5 + 2)
    assert g.Integral(0.5, 2) == pytest.approx(0.875 + 1.5)
    assert g.Integral(-5, 5) == g.Integral()
    assert g.Integral(4, 5) == 0
    assert Graph1D([0, 2], [-1, 1]).Integral() == pytest.approx(0)
    with pytest.raises(ValueError):
        g.Integral(2, 1)


def test_get_random_follows_the_line():
    g = Graph1D([0, 1, 3, 4, 6], [0, 2, 2, 0.5, 0])
    sample = g.GetRandom(20000, rng=1)
    result = stats.kstest(sample, lambda v: np.array([g.Integral(0, t) for t in v]) / g.Integral())
    assert result.pvalue > 1e-3
    assert isinstance(g.GetRandom(rng=1), float)
    np.testing.assert_array_equal(g.GetRandom(5, rng=3), g.GetRandom(5, rng=3))
    assert g.GetRandom((2, 3), rng=1).shape == (2, 3)


@pytest.mark.parametrize("y", [[1, -0.1, 1], [0, 0, 0]])
def test_get_random_needs_a_density(y):
    with pytest.raises(ValueError, match="non-negative"):
        Graph1D([0, 1, 2], y).GetRandom()


# --- drawing --------------------------------------------------------------------

@pytest.fixture
def plt():
    pytest.importorskip("physcanvas")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    yield plt
    plt.close("all")


def test_draw_shows_the_last_fit_until_the_points_change(plt):
    x, y = line_points()
    g = Graph1D(x, y, yerr=0.5, xerr=0.1)
    plain = len(g.Draw("AP").lines)
    g.Fit(pol1, 2, 8)
    curve = g.Draw().lines[-1].get_xdata()
    assert (curve[0], curve[-1]) == (2, 8)
    assert len(g.Draw(fit=False).lines) == plain
    g.y[0] += 1
    assert len(g.Draw().lines) == plain


def test_draw_options(plt):
    g = Graph1D([0, 1, 2], [1, 3, 2])
    ax = g.Draw("L", label="data")
    assert ax.lines[0].get_linestyle() == "-" and ax.get_legend() is not None
    assert ax.lines[0].get_marker() in ("None", None, "")
    assert g.Draw("same") is ax
    assert ax.lines[0].get_color() != ax.lines[1].get_color()
    assert ax.lines[1].get_marker() == "o" and ax.lines[1].get_linestyle() == "None"
    figures = len(plt.get_fignums())
    with pytest.raises(ValueError, match="option"):
        g.Draw("C")
    assert len(plt.get_fignums()) == figures


def test_function1d_can_be_fitted_and_drawn(plt):
    x, y = line_points()
    g = Graph1D(x, y, yerr=0.5)
    f = Function1D(lambda x, a, b: a * x + b, 0, 10, [1, 0])
    g.Fit(f)
    ax = g.Draw()
    assert f.Draw("same") is ax


# --- from_file ---------------------------------------------------------------

def _write(tmp_path, text, name="points.txt"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_from_file_two_columns(tmp_path):
    g = Graph1D.from_file(_write(tmp_path, "# x y\n1 2.1\n2 3.9\n\n3 6.2\n"))
    np.testing.assert_array_equal(g.x, [1, 2, 3])
    np.testing.assert_array_equal(g.y, [2.1, 3.9, 6.2])
    assert g.yerr is None and g.xerr is None


def test_from_file_three_columns_are_x_y_ey(tmp_path):
    g = Graph1D.from_file(_write(tmp_path, "1 2.1 0.2\n2 3.9 0.3\n"))
    np.testing.assert_array_equal(g.yerr, [0.2, 0.3])
    assert g.xerr is None


def test_from_file_four_columns_are_x_y_ex_ey(tmp_path):
    g = Graph1D.from_file(_write(tmp_path, "1 2.1 0.05 0.2\n2 3.9 0.06 0.3\n"))
    np.testing.assert_array_equal(g.xerr, [0.05, 0.06])
    np.testing.assert_array_equal(g.yerr, [0.2, 0.3])


def test_from_file_csv_with_header(tmp_path):
    path = _write(tmp_path, "x,y,ey\n1,2.1,0.2\n2,3.9,0.3\n", "points.csv")
    g = Graph1D.from_file(path, delimiter=",", skiprows=1)
    np.testing.assert_array_equal(g.y, [2.1, 3.9])


def test_from_file_single_point(tmp_path):
    g = Graph1D.from_file(_write(tmp_path, "1 2.1 0.2\n"))
    assert len(g) == 1 and g.yerr[0] == 0.2


def test_from_file_chosen_columns(tmp_path):
    path = _write(tmp_path, "1 99 2.1 0.2\n2 99 3.9 0.3\n")
    g = Graph1D.from_file(path, columns=(0, 2, 3))
    np.testing.assert_array_equal(g.y, [2.1, 3.9])
    np.testing.assert_array_equal(g.yerr, [0.2, 0.3])


def test_from_file_rejects_wrong_number_of_columns(tmp_path):
    with pytest.raises(ValueError, match="5 columns"):
        Graph1D.from_file(_write(tmp_path, "1 2 3 4 5\n"))
    with pytest.raises(ValueError, match="1 columns"):
        Graph1D.from_file(_write(tmp_path, "1\n2\n"))
    with pytest.raises(ValueError, match="2, 3, 4 or 6"):
        Graph1D.from_file(_write(tmp_path, "1 2\n"), columns=(0,))


def test_from_file_rejects_empty_file(tmp_path):
    with pytest.raises(ValueError, match="no points"):
        Graph1D.from_file(_write(tmp_path, "# nothing\n"))


def test_from_file_excel_italian_csv(tmp_path):
    # Excel in Italian: ";" between columns, "," as decimal mark, Windows-1252
    path = tmp_path / "misure.csv"
    path.write_bytes("Tensione (°V);Corrente;Errore\n1,5;2,1;0,2\n2;3,9;0,3\n".encode("cp1252"))
    g = Graph1D.from_file(path, delimiter=";", decimal=",", skiprows=1)
    np.testing.assert_array_equal(g.x, [1.5, 2.0])
    np.testing.assert_array_equal(g.yerr, [0.2, 0.3])


def test_from_file_utf8_with_bom(tmp_path):
    path = tmp_path / "points.csv"
    path.write_text("1.5,2.1\n2,3.9\n", encoding="utf-8-sig")
    g = Graph1D.from_file(path, delimiter=",")
    np.testing.assert_array_equal(g.x, [1.5, 2.0])


def test_from_file_decimal_comma_with_spaces(tmp_path):
    g = Graph1D.from_file(_write(tmp_path, "1,5 2,1\n2 3,9\n"), decimal=",")
    np.testing.assert_array_equal(g.y, [2.1, 3.9])


def test_from_file_suggests_decimal_comma(tmp_path):
    with pytest.raises(ValueError, match='decimal=","'):
        Graph1D.from_file(_write(tmp_path, "1,5 2,1\n"))


def test_from_file_rejects_comma_as_both(tmp_path):
    with pytest.raises(ValueError, match="cannot be"):
        Graph1D.from_file(_write(tmp_path, "1,5\n"), delimiter=",", decimal=",")
    with pytest.raises(ValueError, match="decimal must"):
        Graph1D.from_file(_write(tmp_path, "1 2\n"), decimal=";")


# --- asymmetric errors, as TGraphAsymmErrors --------------------------------

def test_asymmetric_errors_are_stored_as_low_and_high_rows():
    g = Graph1D([1, 2, 3], [2, 4, 6], yerr_low=0.1, yerr_high=[0.2, 0.3, 0.4])
    assert g.yerr.shape == (2, 3)
    np.testing.assert_array_equal(g.yerr_low, [0.1, 0.1, 0.1])
    np.testing.assert_array_equal(g.yerr_high, [0.2, 0.3, 0.4])
    assert g.xerr is None and g.xerr_low is None
    np.testing.assert_array_equal(g.copy().yerr, g.yerr)
    # The same form is accepted back, as in Matplotlib
    np.testing.assert_array_equal(Graph1D(g.x, g.y, yerr=g.yerr).yerr, g.yerr)


def test_equal_low_and_high_errors_are_symmetric():
    g = Graph1D([1, 2], [2, 4], yerr_low=0.2, yerr_high=0.2, xerr=[0.1, 0.3])
    assert g.yerr.shape == (2,)
    np.testing.assert_array_equal(g.yerr_low, g.yerr_high)
    np.testing.assert_array_equal(g.xerr_low, [0.1, 0.3])


def test_asymmetric_errors_rejected_when_inconsistent():
    with pytest.raises(ValueError, match="together"):
        Graph1D([1, 2], [2, 4], yerr_low=0.1)
    with pytest.raises(ValueError, match="either"):
        Graph1D([1, 2], [2, 4], yerr=0.1, yerr_low=0.1, yerr_high=0.2)
    with pytest.raises(ValueError, match="non-negative"):
        Graph1D([1, 2], [2, 4], yerr_low=-0.1, yerr_high=0.2)
    with pytest.raises(ValueError, match="two rows"):
        Graph1D([1, 2, 3], [2, 4, 6], yerr=np.ones((3, 3)))


def _root_chi2(graph, parameters):
    """ROOT's chi-square for asymmetric errors on y: the error on the side of the curve."""
    curve = parameters[0] + parameters[1] * graph.x
    errors = np.where(curve > graph.y, graph.yerr_high, graph.yerr_low)
    return np.sum(((graph.y - curve) / errors) ** 2)


def test_asymmetric_fit_minimizes_the_root_chi2():
    from scipy.optimize import minimize

    rng = np.random.default_rng(3)
    x = np.linspace(0, 10, 15)
    g = Graph1D(
        x, 2 * x + 1 + rng.normal(0, 0.5, 15),
        yerr_low=rng.uniform(0.2, 0.4, 15), yerr_high=rng.uniform(0.6, 1.0, 15),
    )
    fit = g.Fit(pol1)
    reference = minimize(
        lambda p: _root_chi2(g, p), [0.0, 1.0], method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000},
    )
    np.testing.assert_allclose(fit.parameters, reference.x, rtol=1e-6)
    assert fit.chi2 == pytest.approx(reference.fun, rel=1e-9)
    assert "Asymmetric errors" in fit.report()


def test_asymmetric_fit_with_equal_sides_matches_symmetric_fit():
    x = np.linspace(0, 10, 12)
    y = 2 * x + 1 + np.random.default_rng(5).normal(0, 0.5, 12)
    errors = np.vstack([np.full(12, 0.5), np.full(12, 0.5 + 1e-12)])
    asymmetric = Graph1D(x, y, yerr=errors).Fit(pol1)
    symmetric = Graph1D(x, y, yerr=0.5).Fit(pol1)
    # The minimizer stops at relative changes of about 1.5e-8 (xtol of curve_fit),
    # which differ between platforms: compare in units of the parameter errors
    difference = np.abs(asymmetric.parameters - symmetric.parameters)
    assert np.all(difference < 1e-6 * symmetric.errors)
    np.testing.assert_allclose(asymmetric.errors, symmetric.errors, rtol=1e-6)


def test_asymmetric_fit_follows_the_wider_side():
    # With large upper errors the curve can pass above the points at little
    # cost, so it moves up; with large lower errors it moves down
    x = np.linspace(0, 10, 11)
    y = 2 * x + 1 + np.where(np.arange(11) % 2, 0.5, -0.5)
    wide_above = Graph1D(x, y, yerr_low=0.1, yerr_high=1.0).Fit(pol1)
    wide_below = Graph1D(x, y, yerr_low=1.0, yerr_high=0.1).Fit(pol1)
    assert wide_below.parameters[0] < 1 < wide_above.parameters[0]


def test_asymmetric_errors_on_x_use_odr():
    x = np.linspace(1, 10, 12)
    y = 2 * x + 1 + np.random.default_rng(6).normal(0, 0.5, 12)
    fit = Graph1D(x, y, yerr=0.5, xerr_low=0.1, xerr_high=0.3).Fit(pol1)
    assert fit.method == "odr"
    assert fit.parameters[1] == pytest.approx(2, abs=0.2)
    with pytest.raises(ValueError, match="positive xerr"):
        Graph1D(x, y, yerr=0.5, xerr_low=0.0, xerr_high=0.3).Fit(pol1)
    assert Graph1D(x, y, yerr=0.5, xerr_low=0.0, xerr_high=0.3).Fit(pol1, method="chi2")


def test_asymmetric_fit_needs_both_sides_positive():
    with pytest.raises(ValueError, match="below and above"):
        Graph1D([1, 2, 3, 4], [2, 4, 6, 8], yerr_low=0.0, yerr_high=0.3).Fit(pol1)


def test_from_file_six_columns_are_root_asymmetric(tmp_path):
    g = Graph1D.from_file(_write(tmp_path, "# x y exl exh eyl eyh\n1 2 0.1 0.2 0.3 0.4\n2 4 0.1 0.2 0.3 0.5\n"))
    np.testing.assert_array_equal(g.xerr_low, [0.1, 0.1])
    np.testing.assert_array_equal(g.xerr_high, [0.2, 0.2])
    np.testing.assert_array_equal(g.yerr_low, [0.3, 0.3])
    np.testing.assert_array_equal(g.yerr_high, [0.4, 0.5])


def test_asymmetric_errors_are_drawn():
    pytest.importorskip("physcanvas")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = Graph1D([1, 2, 3], [5, 5, 5], yerr_low=0.5, yerr_high=2.0)
    ax = g.Draw(fit=False)
    segments = ax.collections[0].get_segments()
    np.testing.assert_allclose([s[0][1] for s in segments], 4.5)
    np.testing.assert_allclose([s[1][1] for s in segments], 7.0)
    plt.close("all")


def test_old_physcanvas_gives_a_clear_message(monkeypatch):
    pc = pytest.importorskip("physcanvas")

    def old_graph_errors(x, y, *, xerr=None, yerr=None, **kwargs):
        if yerr is not None and np.ndim(yerr) == 2:
            raise ValueError("yerr must match x and y.")

    monkeypatch.setattr(pc, "GraphErrors", old_graph_errors)
    with pytest.raises(ImportError, match="physcanvas 0.6.0"):
        Graph1D([1, 2], [1, 2], yerr_low=0.1, yerr_high=0.2).Draw()
