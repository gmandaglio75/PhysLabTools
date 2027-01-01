"""fit_figure, and pads with shared axes and letters."""
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from physcanvas import Canvas, CanvasSplit, active_canvas, fit_figure

physanalysis = pytest.importorskip("physanalysis")
from physanalysis import Fit, Graph1D, Histogram1D, PeakFit, gaus, pol1  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture
def histogram():
    rng = np.random.default_rng(4)
    return Histogram1D(np.r_[rng.normal(5, 0.5, 1000), rng.uniform(0, 10, 2000)],
                       bins=50, range=(0, 10))


@pytest.fixture
def fit(histogram):
    return histogram.Fit(gaus + pol1, p0=[80, 5, 0.5, 40, 0])


@pytest.fixture
def graph():
    return Graph1D([1, 2, 3, 4, 5, 6], [2.1, 3.9, 6.2, 7.8, 10.3, 11.9], yerr=0.2)


def legend(figure):
    return [text.get_text() for text in figure.top.axes.get_legend().get_texts()]


def points(pad):
    """Markers of the last data set drawn on a pad."""
    return np.array(pad.axes.containers[-1][0].get_xydata())


def test_pulls_below_data_and_curve(histogram, fit):
    figure = fit_figure(fit, x_title="M", y_title="Events", top_title="Run 1")
    assert isinstance(figure, CanvasSplit) and active_canvas() is figure.top
    np.testing.assert_allclose(points(figure.top), np.c_[histogram.centers, histogram.counts])
    np.testing.assert_allclose(points(figure.bottom), np.c_[fit.x, fit.pulls])
    top, bottom = figure.axes
    assert bottom.get_xlabel() == "M" and bottom.get_ylabel() == "Pull"
    assert top.get_ylabel() == "Events" and top.get_title() == "Run 1"
    assert top.get_xlim() == (0, 10)
    assert legend(figure) == [
        "data", "gaus", "pol1",
        f"fit: $\\chi^2$/ndf = {fit.chi2:.1f}/{fit.ndf}, p = {fit.p_value:.2g}"]


def test_residuals_and_ratio(fit):
    expected = fit.statistics.expected
    residual = fit_figure(fit, lower="residual")
    np.testing.assert_allclose(points(residual.bottom)[:, 1], fit.y - expected)
    ratio = fit_figure(fit, lower="ratio")
    np.testing.assert_allclose(points(ratio.bottom)[:, 1], fit.y / expected)
    low, high = ratio.bottom.axes.get_ylim()
    assert low + high == pytest.approx(2)


def test_terms_use_the_parameters_of_the_fit(fit):
    figure = fit_figure(fit)
    expected = [fit.function.component(name) for name in ("gaus", "pol1")]
    drawn = [line for line in figure.top.axes.lines if line.get_linestyle() == "--"]
    assert len(drawn) == 2
    for line, function in zip(drawn, expected):
        np.testing.assert_allclose(line.get_ydata(), function(line.get_xdata()))
    # A later change of the function does not change an old result
    fit.function.SetParameters(1, 1, 1, 1, 1)
    again = [line for line in fit_figure(fit).top.axes.lines if line.get_linestyle() == "--"]
    np.testing.assert_allclose(again[0].get_ydata(), drawn[0].get_ydata())


def test_peaks_and_other_names(histogram):
    fit = PeakFit(histogram, [5], 0.5).run()
    names = legend(fit_figure(fit, labels={"data": "dati", "background": "fondo"}))
    assert names[:3] == ["dati", "fondo", "peaks"]
    assert len(legend(fit_figure(fit, components=False))) == 2
    with pytest.raises(ValueError, match="Unknown labels"):
        fit_figure(fit, labels={"signal": "segnale"})


def test_only_the_range_of_the_fit(histogram):
    fit = histogram.Fit(gaus, 4, 6)
    figure = fit_figure(fit)
    assert figure.top.axes.get_xlim() == (4, 6)
    assert points(figure.bottom)[:, 0].min() > 4 and len(points(figure.bottom)) == fit.x.size


@pytest.mark.parametrize("logy", [False, True])
@pytest.mark.parametrize("mean", [1.0, 5.0, 9.0])
def test_legend_does_not_cover_the_data(mean, logy):
    rng = np.random.default_rng(1)
    h = Histogram1D(np.r_[rng.normal(mean, 0.4, 2000), rng.uniform(0, 10, 1000)],
                    bins=50, range=(0, 10))
    figure = fit_figure(PeakFit(h, [mean], 0.4).run(), logy=logy)
    figure.figure.canvas.draw()
    box = figure.top.axes.get_legend().get_window_extent()
    tips = figure.top.axes.transData.transform(np.c_[h.centers, h.counts + h.errors])
    assert not any(box.contains(*tip) for tip in tips)
    assert np.all(tips[:, 1] <= figure.top.axes.get_window_extent().y1)
    assert figure.top.axes.get_yscale() == ("log" if logy else "linear")


def test_points_with_errors(graph):
    fit = graph.Fit(pol1)
    figure = fit_figure(fit)
    np.testing.assert_allclose(points(figure.bottom)[:, 1], fit.pulls)
    assert "ndf" in legend(figure)[1]
    low, high = figure.top.axes.get_xlim()
    assert low < 1 and high > 6


def test_asymmetric_errors(graph):
    g = Graph1D(graph.x, graph.y, yerr_low=np.full(6, 0.1), yerr_high=np.full(6, 0.3))
    fit_figure(g.Fit(pol1)).figure.canvas.draw()


def test_without_errors_the_chi_square_is_left_out(graph):
    assert legend(fit_figure(Graph1D(graph.x, graph.y).Fit(pol1))) == ["data", "fit"]


@pytest.mark.parametrize("options", [{"yerr": np.full(6, 0.2)}, {"method": "poisson"}])
def test_plain_fit(graph, options):
    fit = Fit(lambda x, a, b: a + b * x, graph.x, graph.y, p0=[1, 2], **options).run()
    figure = fit_figure(fit, legend=False)
    np.testing.assert_allclose(points(figure.bottom)[:, 1], fit.pulls)
    assert figure.top.axes.get_legend() is None


def test_wrong_arguments_leave_no_figure(histogram, graph, fit):
    with pytest.raises(TypeError, match="result of a fit"):
        fit_figure(histogram)
    with pytest.raises(ValueError, match="lower"):
        fit_figure(fit, lower="chi2")
    with pytest.raises(RuntimeError, match="run"):
        fit_figure(Fit(lambda x, a: a * x, graph.x, graph.y, p0=[1]))
    negative = Graph1D(graph.x, -graph.y, yerr=0.1).Fit(pol1)
    with pytest.raises(ValueError, match="positive"):
        fit_figure(negative, logy=True)
    assert not plt.get_fignums()


def test_save(fit, tmp_path):
    figure = fit_figure(fit, style="root")
    figure.save(tmp_path / "a.png")
    figure.save([tmp_path / "b.png", str(tmp_path / "c.pdf")])
    assert {p.name for p in tmp_path.iterdir()} == {"a.png", "b.png", "c.pdf"}


def test_pads_with_shared_axes_and_letters():
    c = Canvas("title")
    c.Divide(2, 2, share="xy", labels=True)
    pads = c.figure.axes
    assert [ax.get_title(loc="left") for ax in pads] == ["(a)", "(b)", "(c)", "(d)"]
    c.cd(1).x_range(0, 7)
    c.y_range(0, 3)
    c.title("first")
    c.clear()
    assert pads[2].get_xlim() == (0, 7) and pads[3].get_xlim() != (0, 7)
    assert pads[1].get_ylim() == (0, 3) and pads[3].get_ylim() != (0, 3)
    assert pads[0].get_title(loc="left") == "(a)" and pads[0].get_title() == "first"


def test_pads_are_independent_by_default():
    c = Canvas()
    c.Divide(1, 2)
    c.cd(1).x_range(0, 7)
    assert c.cd(2).axes.get_xlim() != (0, 7)
    assert c.axes.get_title(loc="left") == ""
    with pytest.raises(ValueError, match="share"):
        c.Divide(2, 1, share="z")


def test_many_letters():
    c = Canvas()
    c.Divide(7, 4, labels=True)
    titles = [ax.get_title(loc="left") for ax in c.figure.axes]
    assert titles[25:] == ["(z)", "(aa)", "(ab)"]
