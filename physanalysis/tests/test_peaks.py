"""Background, search and fit of peaks, checked with toy spectra of known content."""
import warnings

import numpy as np
import pytest
from scipy.integrate import quad

from physanalysis import Histogram1D, PeakFit, PeakSearch, snip
from physanalysis.peaks import _SHAPES

EDGES = np.arange(0, 1001.0)
X = EDGES[:-1] + 0.5


def gaussian(mean, events, sigma, x=X):
    return events / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - mean) / sigma) ** 2)


def histogram(expected, rng, edges=EDGES):
    return Histogram1D(counts=rng.poisson(expected).astype(float), edges=edges)


# --- background ----------------------------------------------------------------

def test_snip_removes_peaks_and_keeps_a_smooth_background():
    background = 200 * np.exp(-X / 400) + 20
    spectrum = background + gaussian(300, 2000, 3) + gaussian(700, 800, 4)
    estimate = snip(spectrum, 20)
    np.testing.assert_allclose(estimate, background, rtol=0.03)
    assert np.all(estimate <= spectrum + 1e-9)


def test_background_follows_the_true_one_with_noise():
    rng = np.random.default_rng(1)
    truth = 200 * np.exp(-X / 400) + 20
    h = histogram(truth + gaussian(300, 2000, 3), rng)
    estimate = h.background(20)
    assert isinstance(estimate, Histogram1D)
    np.testing.assert_array_equal(estimate.edges, h.edges)
    # Smoothing first keeps the estimate close to the truth, not to the
    # lower edge of the fluctuations
    assert abs(np.mean(estimate.counts - truth)) < 3
    assert np.mean(h.background(20, smoothing=0).counts - truth) < -5


def test_snip_checks_its_arguments():
    with pytest.raises(ValueError, match="iterations"):
        snip(np.ones(10), 0)
    with pytest.raises(ValueError, match="smoothing"):
        snip(np.ones(10), 3, smoothing=-1)


def test_bins_of_different_widths_are_refused():
    h = Histogram1D(counts=np.ones(4), edges=[0, 1, 2, 4, 8])
    with pytest.raises(ValueError, match="equal width"):
        h.background()
    with pytest.raises(ValueError, match="equal width"):
        h.find_peaks(1)


# --- search --------------------------------------------------------------------

def test_peaks_are_found_where_they_are():
    rng = np.random.default_rng(2)
    true = [150, 400, 700, 850]
    expected = 200 * np.exp(-X / 400) + 20 + sum(gaussian(m, 500, 3) for m in true)
    peaks = histogram(expected, rng).find_peaks(3)
    assert isinstance(peaks, PeakSearch)
    assert len(peaks) == 4
    np.testing.assert_allclose(peaks.positions, true, atol=1.0)
    assert np.all(peaks.significances >= 4)
    np.testing.assert_allclose(peaks.heights, 500 / (3 * np.sqrt(2 * np.pi)), rtol=0.3)
    assert "4 peaks" in peaks.report()


def test_few_false_peaks_on_pure_background():
    # Up to the ends, with a steep background that only a filter blind to
    # slopes leaves alone
    rng = np.random.default_rng(3)
    backgrounds = [np.full(X.size, 100.0), 2000 * np.exp(-X / 100) + 20,
                   np.full(X.size, 2.0)]
    false = sum(histogram(b, rng).find_peaks(3).n_peaks
                for b in backgrounds for _ in range(30))
    assert false <= 3


def test_weak_peaks_are_found_and_close_ones_separated():
    rng = np.random.default_rng(4)
    found = pair = 0
    for _ in range(40):
        expected = (200 * np.exp(-X / 400) + 20 + gaussian(300, 250, 3)
                    + gaussian(800, 400, 3) + gaussian(812, 400, 3))
        positions = histogram(expected, rng).find_peaks(3).positions
        found += np.any(np.abs(positions - 300) < 3)
        pair += np.any(np.abs(positions - 800) < 3) and np.any(np.abs(positions - 812) < 3)
    assert found >= 36 and pair >= 36


def test_search_range_and_arguments():
    rng = np.random.default_rng(5)
    h = histogram(50 + gaussian(200, 800, 3) + gaussian(600, 800, 3), rng)
    np.testing.assert_allclose(h.find_peaks(3, xmin=400).positions, [600], atol=1)
    with pytest.raises(ValueError, match="positive"):
        h.find_peaks(0)
    with pytest.raises(ValueError, match="half a bin"):
        h.find_peaks(0.2)


# --- fit -----------------------------------------------------------------------

def test_fit_of_overlapping_peaks_has_calibrated_errors():
    # Two peaks 2.5 sigma apart: the areas scatter around the truth as their
    # errors say
    rng = np.random.default_rng(6)
    edges = np.arange(0, 201.0)
    x = edges[:-1] + 0.5
    truth = np.array([400.0, 300.0])
    pulls = []
    for _ in range(150):
        expected = 50 - 0.1 * x + gaussian(100, 400, 4, x) + gaussian(110, 300, 4, x)
        fit = PeakFit(histogram(expected, rng, edges), [98, 113], 3.5).run()
        pulls.append((fit.areas - truth) / fit.area_errors)
    pulls = np.array(pulls)
    assert np.all(np.abs(pulls.mean(axis=0)) < 0.25)
    assert np.all(np.abs(pulls.std(axis=0) - 1) < 0.15)


def test_widths_growing_with_the_square_root():
    rng = np.random.default_rng(7)
    edges = np.arange(0, 201.0)
    x = edges[:-1] + 0.5
    means = np.array([40.0, 100.0, 160.0])
    sigmas = np.sqrt(4 + 0.12 * means)
    pulls, widths = [], []
    for _ in range(80):
        expected = 50 - 0.1 * x + sum(gaussian(m, 300, s, x) for m, s in zip(means, sigmas))
        fit = PeakFit(histogram(expected, rng, edges), [42, 98, 158], 3.5, widths="sqrt").run()
        pulls.append((fit.areas - 300) / fit.area_errors)
        widths.append((fit.sigmas - sigmas) / fit.sigma_errors)
    assert np.all(np.abs(np.mean(pulls, axis=0)) < 0.3)
    assert np.all(np.abs(np.std(pulls, axis=0) - 1) < 0.2)
    assert np.all(np.abs(np.mean(widths, axis=0)) < 0.4)


def test_search_then_fit():
    rng = np.random.default_rng(8)
    expected = 200 * np.exp(-X / 400) + 20 + gaussian(300, 600, 3) + gaussian(700, 400, 3)
    h = histogram(expected, rng)
    fit = h.find_peaks(3).Fit("expo")
    np.testing.assert_allclose(fit.positions, [300, 700], atol=1)
    assert np.all(np.abs(fit.areas - [600, 400]) < 4 * fit.area_errors)
    assert fit.parameter_names[:4] == ["N1", "N2", "Mean1", "Mean2"]
    assert "Peaks" in fit.report()
    # As after Histogram1D.Fit, Draw shows the fitted curve
    assert h._fitted is not None


def test_parts_of_the_fit():
    rng = np.random.default_rng(9)
    edges = np.arange(0, 201.0)
    x = edges[:-1] + 0.5
    h = histogram(30 + gaussian(80, 500, 4, x) + gaussian(130, 300, 4, x), rng, edges)
    fit = PeakFit(h, [80, 130], 4, widths="free").run()
    peak = fit.peak(1)
    assert peak.parameters[0] == pytest.approx(fit.areas[1])
    # Bins of width 1: the peak summed over the bins gives its events
    assert np.sum(peak(x)) == pytest.approx(fit.areas[1], rel=1e-3)
    assert peak.covariance.shape == (3, 3)
    total = fit.peak(0)(x) + peak(x) + fit.background_function()(x)
    np.testing.assert_allclose(total, fit.function(x), rtol=1e-9)
    with pytest.raises(ValueError, match="out of range"):
        fit.peak(2)


def test_fit_without_background():
    rng = np.random.default_rng(10)
    edges = np.arange(0, 101.0)
    x = edges[:-1] + 0.5
    fit = PeakFit(histogram(gaussian(50, 1000, 3, x), rng, edges), [50], 3,
                  background=None).run()
    assert fit.background_function() is None
    assert abs(fit.areas[0] - 1000) < 4 * fit.area_errors[0]
    assert fit.sigmas[0] == pytest.approx(3, rel=0.15)


def test_fit_checks_its_arguments():
    rng = np.random.default_rng(11)
    h = histogram(np.full(X.size, 5.0), rng)
    with pytest.raises(ValueError, match="No peaks were found"):
        h.find_peaks(3).Fit()
    with pytest.raises(ValueError, match="widths"):
        PeakFit(h, [500], 3, widths="wide")
    with pytest.raises(ValueError, match="background"):
        PeakFit(h, [500], 3, background="gaus")
    with pytest.raises(ValueError, match="range"):
        PeakFit(h, [500], 3, xmin=600, xmax=900)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = PeakFit(h, [500, 950], 3, xmax=900)
    assert fit.n_peaks == 1


def test_no_false_peak_where_a_tail_meets_the_end():
    # The tail of a large peak near the end of the histogram, then a flat
    # background: the cut filter there must not see a peak
    rng = np.random.default_rng(12)
    edges = np.arange(0, 1025.0)
    x = edges[:-1] + 0.5
    expected = 1.5 + 0.2 * np.exp(-x / 150) * 50 + gaussian(908, 1320, 18, x)
    for _ in range(20):
        positions = histogram(expected, rng, edges).find_peaks(12).positions
        np.testing.assert_allclose(positions, [908], atol=6)


def test_one_peak_for_each_broad_structure():
    # Maxima that the fluctuations make on a broad bump are one peak
    rng = np.random.default_rng(13)
    for _ in range(20):
        peaks = histogram(100 + gaussian(500, 6000, 15), rng).find_peaks(6)
        assert peaks.n_peaks == 1


# --- other shapes --------------------------------------------------------------

SHORT = np.arange(0, 201.0)
SHAPES = {"gaus": (3.0,), "crystal_ball": (4.0, 1.2, 3.0), "breit_wigner": (6.0,),
          "relativistic_breit_wigner": (6.0,), "voigt": (3.0, 6.0)}


def spectrum(shape, peaks, background=60.0):
    """Exact contents of the bins; ``peaks`` are (events, mean, parameters)."""
    nodes = np.linspace(SHORT[:-1], SHORT[1:], 41)
    weights = np.full((41, 1), 1 / 40)
    weights[[0, -1]] /= 2
    return background + sum(
        N * np.sum(weights * _SHAPES[shape](nodes, mean, *own), axis=0) for N, mean, own in peaks)


@pytest.mark.parametrize("shape, own", [*SHAPES.items(), ("crystal_ball", (4.0, -1.2, 3.0))])
def test_shapes_have_unit_area(shape, own):
    def density(x):
        return float(_SHAPES[shape](x, 50.0, *own))
    area = quad(density, -np.inf, 50, limit=900)[0] + quad(density, 50, np.inf, limit=900)[0]
    assert area == pytest.approx(1, abs=1e-6)


def test_shapes_agree_with_the_functions():
    from physanalysis import breit_wigner, crystal_ball, relativistic_breit_wigner
    x = np.linspace(20, 80, 200)
    for shape, function in (("crystal_ball", crystal_ball), ("breit_wigner", breit_wigner),
                            ("relativistic_breit_wigner", relativistic_breit_wigner)):
        own = SHAPES[shape]
        density = _SHAPES[shape](x, 50.0, *own)
        top = float(_SHAPES[shape](50.0, 50.0, *own))
        np.testing.assert_allclose(density, function(0, 100, [top, 50.0, *own])(x), rtol=1e-9)
    # A negative Alpha is the mirror image
    np.testing.assert_allclose(_SHAPES["crystal_ball"](x, 50.0, 4.0, -1.2, 3.0),
                               _SHAPES["crystal_ball"](100 - x, 50.0, 4.0, 1.2, 3.0))


@pytest.mark.parametrize("shape, options", [
    ("crystal_ball", {}), ("breit_wigner", {}), ("voigt", {}),
    ("relativistic_breit_wigner", {}),
    ("breit_wigner", {"widths": "common"}), ("voigt", {"widths": "free"}),
    ("crystal_ball", {"widths": "free", "fixed": {"Power": 3}}),
])
def test_exact_spectra_are_recovered(shape, options):
    own = SHAPES[shape]
    h = Histogram1D(counts=spectrum(shape, [(40000, 80, own), (30000, 125, own)]), edges=SHORT)
    fit = PeakFit(h, [82, 123], 5, shape=shape, background="pol0", method="poisson",
                  **options).run()
    np.testing.assert_allclose(fit.areas, [40000, 30000], rtol=0.01)
    np.testing.assert_allclose(fit.positions, [80, 125], atol=0.02)
    if shape.endswith("breit_wigner"):
        assert fit.sigmas is None and fit.sigma_errors is None
        np.testing.assert_allclose(fit.gammas, 6, rtol=0.01)
    else:
        np.testing.assert_allclose(fit.sigmas, own[0], rtol=0.02)
    if shape == "voigt":
        np.testing.assert_allclose(fit.gammas, 6, rtol=0.02)
        assert fit.gamma_errors.shape == (2,)
    if shape == "crystal_ball":
        assert fit.gammas is None
        assert fit.function.GetParameter("Alpha") == pytest.approx(1.2, rel=0.02)
    total = sum(fit.peak(k)(X[:200]) for k in range(2)) + fit.background_function()(X[:200])
    np.testing.assert_allclose(total, fit.function(X[:200]), rtol=1e-9)
    assert "Events" in fit.report()


@pytest.mark.parametrize("shape, widths, options", [
    ("crystal_ball", [(4, 1.2, 3), (4, 1.2, 3)], {"fixed": {"Power": 3}}),
    ("breit_wigner", [(6,), (10,)], {}),
    ("voigt", [(3, 6), (3, 10)], {"fixed": {"Sigma": 3}}),
])
def test_other_shapes_have_calibrated_errors(shape, widths, options):
    rng = np.random.default_rng(12)
    truth = np.array([4000.0, 3000.0])
    mean = spectrum(shape, [(4000, 80, widths[0]), (3000, 125, widths[1])])
    pulls = []
    for _ in range(50):
        fit = PeakFit(histogram(mean, rng, SHORT), [82, 123], 5, shape=shape, **options).run()
        pulls.append((fit.areas - truth) / fit.area_errors)
        if fit.gammas is not None:
            pulls[-1] = np.append(pulls[-1], (fit.gammas - [6, 10]) / fit.gamma_errors)
    assert np.all(np.abs(np.mean(pulls, axis=0)) < 0.5)
    assert np.all(np.abs(np.std(pulls, axis=0) - 1) < 0.35)


def test_tail_on_the_right():
    h = Histogram1D(counts=spectrum("crystal_ball", [(40000, 80, (4, -1.2, 3))]), edges=SHORT)
    fit = PeakFit(h, [80], 4, shape="crystal_ball", background="pol0", method="poisson",
                  start={"Alpha": -1.5}).run()
    assert fit.function.GetParameter("Alpha") == pytest.approx(-1.2, rel=0.02)
    assert fit.areas[0] == pytest.approx(40000, rel=0.01)


def test_search_then_fit_with_a_shape():
    rng = np.random.default_rng(13)
    h = histogram(spectrum("breit_wigner", [(4000, 60, (6,)), (4000, 140, (6,))]), rng, SHORT)
    fit = h.find_peaks(3, threshold=6).Fit(shape="breit_wigner")
    np.testing.assert_allclose(fit.positions, [60, 140], atol=1.5)
    assert fit.parameter_names[:6] == ["N1", "N2", "Mean1", "Mean2", "Gamma1", "Gamma2"]


def test_fixed_parameters_and_events_in_the_range():
    h = Histogram1D(counts=spectrum("voigt", [(40000, 100, (3, 6))]), edges=SHORT)
    fit = PeakFit(h, [100], 4, shape="voigt", method="poisson", fixed={"Sigma": 3}).run()
    assert fit.sigmas[0] == 3 and fit.sigma_errors[0] == 0
    peak = fit.peak(0)
    assert peak.parameter_names == ["N", "Mean", "Sigma", "Gamma"]
    # Part of the tails is outside the range
    assert 0.9 * fit.areas[0] < peak.Integral() < 0.99 * fit.areas[0]


@pytest.mark.parametrize("options, message", [
    ({"shape": "square"}, "shape"),
    ({"shape": "breit_wigner", "widths": "sqrt"}, "voigt"),
    ({"shape": "relativistic_breit_wigner", "widths": "sqrt"}, "voigt"),
    ({"fixed": {"Power": 3}}, "Unknown parameter"),
    ({"shape": "crystal_ball", "fixed": {"Power": 0.5}}, "outside its limits"),
    ({"start": {"Sigma": -1}}, "outside its limits"),
])
def test_shape_arguments(options, message):
    h = Histogram1D(counts=spectrum("gaus", [(4000, 100, (3,))]).round(), edges=SHORT)
    with pytest.raises(ValueError, match=message):
        PeakFit(h, [100], 3, **options)


def test_relativistic_shape():
    rel, simple = _SHAPES["relativistic_breit_wigner"], _SHAPES["breit_wigner"]
    x = np.linspace(99, 101, 50)
    np.testing.assert_allclose(rel(x, 100.0, 0.1), simple(x, 100.0, 0.1), rtol=0.03)  # narrow
    # Broad: the known formula, and nothing at negative mass
    m, g = 0.775, 0.149
    gamma = np.sqrt(m**2 * (m**2 + g**2))
    k = 2 * np.sqrt(2) * m * g * gamma / (np.pi * np.sqrt(m**2 + gamma))
    assert float(rel(0.9, m, g)) == pytest.approx(k / ((0.9**2 - m**2)**2 + m**2 * g**2))
    assert float(rel(-0.775, m, g)) == 0
    h = Histogram1D(counts=np.full(20, 100.0), edges=np.linspace(-1, 1, 21))
    with pytest.raises(ValueError, match="positive x"):
        PeakFit(h, [-0.5], 0.1, shape="relativistic_breit_wigner")


def test_broad_resonances_over_an_exponential_polynomial():
    edges = np.linspace(0.4, 1.6, 241)
    nodes = np.linspace(edges[:-1], edges[1:], 11)
    rel = _SHAPES["relativistic_breit_wigner"]
    truth = np.array([20000, 6000, 0.775, 1.275, 0.149, 0.100])
    x = nodes - 1.0
    mean = (0.005 * (20000 * rel(nodes, 0.775, 0.149) + 6000 * rel(nodes, 1.275, 0.100))
            + np.exp(6 + 0.6 * x - 2.5 * x**2)).mean(axis=0)
    rng = np.random.default_rng(14)
    pulls = []
    for _ in range(40):
        fit = PeakFit(histogram(mean, rng, edges), [0.78, 1.27], 0.05,
                      shape="relativistic_breit_wigner", background="expo_pol2").run()
        values = np.concatenate([fit.areas, fit.positions, fit.gammas])
        errors = np.concatenate([fit.area_errors, fit.position_errors, fit.gamma_errors])
        pulls.append((values - truth) / errors)
    assert np.all(np.abs(np.mean(pulls, axis=0)) < 0.55)
    assert np.all(np.abs(np.std(pulls, axis=0) - 1) < 0.4)
