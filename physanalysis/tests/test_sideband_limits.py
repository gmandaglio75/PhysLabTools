import numpy as np
import pytest
from scipy.stats import norm, poisson

from physanalysis import Histogram1D, SidebandFit, cls_limit, sideband_limits
from physanalysis.cls import _Counting

EDGES = np.linspace(0.0, 0.4, 201)
X = 0.5 * (EDGES[1:] + EDGES[:-1])
SIGMA = 0.004
MANY = 3000 * (1 + X)  # enough events for the Gaussian calculation


def peak(events, center=0.2, sigma=SIGMA):
    return events * np.diff(norm.cdf(EDGES, center, sigma))


def spectrum(mean, seed=1):
    return Histogram1D(counts=np.random.default_rng(seed).poisson(mean), edges=EDGES)


def exact_histogram(mean):
    return Histogram1D(counts=np.round(mean), edges=EDGES)


def test_exact_calculation_is_cls_limit():
    h = spectrum(20 * (1 + X))
    r = sideband_limits(h, SIGMA, [X[100]])
    assert r.calculation == "exact"
    fit = SidebandFit(h, X[100], resolution=SIGMA)
    shape = np.diff(norm.cdf(fit.data.edges, X[100], SIGMA))
    limit = cls_limit(fit.data, fit.background, shape, background_error=r.background_error[0])
    assert r.observed[0] == pytest.approx(limit.observed)
    assert r.expected[0] == pytest.approx(limit.expected)
    assert r.band_1sigma[0] == pytest.approx(limit.band_1sigma)
    assert r.band_2sigma[0] == pytest.approx(limit.band_2sigma)


@pytest.mark.parametrize("events", [0, 1500, -400])
def test_gaussian_calculation_agrees_with_the_exact_one(events):
    h = spectrum(MANY + peak(events))
    exact, gaussian = (sideband_limits(h, SIGMA, [X[100]], calculation=c)
                       for c in ("exact", "gaussian"))
    for name in ("observed", "expected", "band_1sigma", "band_2sigma"):
        assert getattr(gaussian, name) == pytest.approx(getattr(exact, name), rel=0.04), name
    assert gaussian.p_value == pytest.approx(exact.p_value, abs=0.01)
    assert sideband_limits(h, SIGMA, [X[100]]).calculation == "gaussian"


def test_p_value_includes_the_observed_count():
    # One bin without error: the probability of at least 7 events
    counting = _Counting([7], [3.0], [1.0], 0.0, 0.0)
    counting.levels(0.01)
    assert counting.p_value == pytest.approx(poisson.sf(6, 3.0), rel=1e-9)
    counting = _Counting([0], [3.0], [1.0], 0.0, 0.0)
    counting.levels(0.01)
    assert counting.p_value == 1.0


@pytest.mark.filterwarnings("ignore:.*sideband fits are poor")  # the signal is in the sidebands
def test_signal_is_found_and_measured():
    r = sideband_limits(spectrum(MANY + peak(3000, X[100])), SIGMA)
    k = np.argmin(r.p_value)
    assert abs(r.center[k] - X[100]) < 1.5 * SIGMA
    assert r.significance[k] > 5
    assert r.significance == pytest.approx(norm.isf(r.p_value))
    i = np.argmin(abs(r.center - X[100]))
    assert abs(r.n_signal[i] - 3000) < 3 * r.error[i]
    assert r.observed[i] > 3000 > 2 * r.expected[i]


def test_no_excess_with_exact_background():
    r = sideband_limits(exact_histogram(MANY), SIGMA, [X[100]])
    assert r.p_value[0] == pytest.approx(0.5, abs=0.02)
    assert r.observed == pytest.approx(r.expected, rel=0.02)


def test_large_deficit_does_not_stop_the_search():
    h = spectrum(300 * (1 + X) - peak(900, X[100]))
    r = sideband_limits(h, SIGMA, X[98:103])
    assert r.calculation == "exact" and r.significance.min() < -6
    assert np.all(np.isfinite(r.observed)) and np.all(r.observed < r.expected)


def test_error_is_averaged_between_neighbors():
    r = sideband_limits(spectrum(MANY), SIGMA)
    single = r.scan.relative_error
    assert np.std(np.diff(r.fit_error)) < 0.6 * np.std(np.diff(single))
    assert np.sqrt(np.mean(r.fit_error**2)) == pytest.approx(np.sqrt(np.mean(single**2)), rel=0.1)
    # The result does not depend on which other centers are studied
    one = sideband_limits(spectrum(MANY), SIGMA, [r.center[50]])
    assert one.fit_error[0] == pytest.approx(r.fit_error[50])
    assert one.observed[0] == pytest.approx(r.observed[50])


def test_variations():
    h = spectrum(MANY)
    centers = X[90:111]
    plain = sideband_limits(h, SIGMA, centers)
    assert np.all(plain.systematic == 0) and np.all(plain.n_variations == 0)
    same = sideband_limits(h, SIGMA, centers, variations=[{"outer": 15}])
    assert np.all(same.systematic == 0) and np.all(same.n_variations == 1)
    varied = sideband_limits(h, SIGMA, centers, variations=True)
    assert np.all(varied.systematic > 0) and np.all(varied.n_variations >= 5)
    assert varied.background_error == pytest.approx(np.hypot(plain.fit_error, varied.systematic))
    assert np.all(varied.expected > plain.expected)


def test_systematic_is_the_rms_of_the_changes():
    # Constant changes are not altered by the average between neighbors
    h = exact_histogram(30000 + 200000 * (X - 0.2) ** 2)
    options = dict(degree=0, calculation="gaussian")
    r = sideband_limits(h, SIGMA, [X[100]], variations=[{"outer": 10}, {"outer": 12}], **options)
    changes = [SidebandFit(h, X[100], resolution=SIGMA, degree=0, outer=o).n_background
               / SidebandFit(h, X[100], resolution=SIGMA, degree=0).n_background - 1
               for o in (10, 12)]
    assert r.systematic[0] == pytest.approx(np.sqrt(np.mean(np.square(changes))), rel=0.1)


def test_custom_signal_and_bin_fraction():
    h = spectrum(MANY)
    gaussian = sideband_limits(h, SIGMA, X[95:106])
    custom = sideband_limits(h, SIGMA, X[95:106],
                             signal=lambda edges, c: 0.5 * np.diff(norm.cdf(edges, c, SIGMA)))
    assert custom.observed == pytest.approx(2 * gaussian.observed)  # half the efficiency
    assert custom.p_value == pytest.approx(gaussian.p_value)
    central = norm.cdf(0.25) - norm.cdf(-0.25)  # bins of half a sigma
    assert gaussian.bin_fraction == pytest.approx(np.full(11, central))
    peak_height = gaussian.histogram("observed", per_bin=True)
    assert peak_height.counts == pytest.approx(gaussian.observed * central)
    assert peak_height.edges == pytest.approx(EDGES[95:107])


@pytest.mark.parametrize("events", [600, 1200])
def test_limits_do_not_exclude_a_true_signal(events):
    rng = np.random.default_rng(7)
    excluded = 0
    for _ in range(150):
        h = Histogram1D(counts=rng.poisson(MANY + peak(events, X[100])), edges=EDGES)
        excluded += sideband_limits(h, SIGMA, [X[100]]).observed[0] < events
    assert excluded / 150 < 0.10 + 2.5 * np.sqrt(0.1 * 0.9 / 150)


@pytest.mark.filterwarnings("ignore:.*sideband fits are poor")
def test_global_p_value():
    centers = X[70:131:2]
    quiet = sideband_limits(spectrum(MANY, seed=3), SIGMA, centers)
    g = quiet.global_p_value(30, rng=1)
    assert quiet.p_value.min() < g.p_value <= 1 and g.n_toys == 30
    assert 0.5 < g.width < 1.3
    assert g == quiet.global_p_value(30, rng=1)
    assert "Global p-value" in g.report()

    loud = sideband_limits(spectrum(MANY + peak(4000, X[100])), SIGMA, centers)
    for background in (MANY, lambda x: 3000 * (1 + x)):
        g = loud.global_p_value(20, background=background, rng=1)
        assert g.p_value == pytest.approx(1 / 21) and abs(g.center - X[100]) < 1.5 * SIGMA


def test_report_save_and_draw(tmp_path):
    pytest.importorskip("physcanvas")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = sideband_limits(spectrum(MANY), SIGMA, X[90:111])
    assert "21 positions" in r.report() and "90% CL" in r.report()
    r.save(tmp_path / "limits.txt")
    table = np.genfromtxt(tmp_path / "limits.txt", names=True)
    assert table["observed"] == pytest.approx(r.observed, rel=1e-6)
    assert table["band_2sigma_high"] == pytest.approx(r.band_2sigma[:, 1], rel=1e-6)
    for option in ("", "B", "P"):
        ax = r.Draw(option, ax=plt.subplots()[1], label="observed")
        assert len(ax.lines) >= 1
    assert ax.get_yscale() == "log"
    with pytest.raises(ValueError, match="option"):
        r.Draw("Z")
    plt.close("all")


@pytest.mark.parametrize("options, message", [
    ({"calculation": "fast"}, "calculation"),
    ({"confidence_level": 1.0}, "confidence_level"),
    ({"variations": [{"resolution": 0.01}]}, "resolution"),
    ({"variations": [{"degree": -1}]}, "degree"),
    ({"signal": lambda e, c: np.zeros(e.size - 1)}, "signal"),
    ({"signal": lambda e, c: np.ones(3)}, "signal"),
])
def test_invalid_arguments(options, message):
    with pytest.raises(ValueError, match=message):
        sideband_limits(spectrum(MANY), SIGMA, [0.2], **options)


def test_weighted_histograms_are_refused():
    h = Histogram1D(counts=MANY, errors=np.full(X.size, 5.0), edges=EDGES)
    with pytest.raises(ValueError, match="unweighted"):
        sideband_limits(h, SIGMA)


def test_invalid_results_requests():
    r = sideband_limits(spectrum(MANY), SIGMA, [X[90], X[100]])
    with pytest.raises(ValueError, match="name"):
        r.histogram("limits")
    with pytest.raises(ValueError, match="consecutive"):
        r.histogram()
    with pytest.raises(ValueError, match="n_toys"):
        r.global_p_value(0)
    with pytest.raises(ValueError, match="background"):
        r.global_p_value(5, background=[1.0, 2.0])
