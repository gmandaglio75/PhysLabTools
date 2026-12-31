import numpy as np
import pytest

from physanalysis import Histogram1D, SidebandFit, cls_limit, sideband_scan

EDGES = np.linspace(0.511, 0.991, 241)
X = 0.5 * (EDGES[1:] + EDGES[:-1])


def spectrum(mean, seed=1):
    return Histogram1D(counts=np.random.default_rng(seed).poisson(mean), edges=EDGES)


# Bins 122-152 of a simulated spectrum fitted in ROOT 6.40 (Minuit) by the
# macro of the KLOE analysis, which wrote 1297.69 +- 13.8467 (95%)
ROOT_COUNTS = [
    1265, 1360, 1267, 1274, 1262, 1306, 1364, 1271, 1297, 1293, 1237, 1269, 1284, 1295, 1230, 1267,
    1269, 1374, 1299, 1339, 1286, 1320, 1362, 1278, 1319, 1305, 1288, 1244, 1318, 1323, 1333,
]


def test_reproduces_the_root_macro():
    h = Histogram1D(counts=ROOT_COUNTS, edges=EDGES[121:153])
    fit = SidebandFit(h, h.centers[15], inner=2, degree=(0, 1), selection="chi2", method="chi2")
    assert fit.degree == 0 and fit.ndf == 25
    assert fit.background.counts[2] == pytest.approx(1297.69, abs=0.005)
    assert 1.959964 * fit.stat_error / 5 == pytest.approx(13.8467, abs=5e-5)
    assert fit.chi2 == pytest.approx(23.1262, abs=5e-5)


def test_least_squares_match_numpy():
    h = spectrum(1300 + 900 * (X - 0.75))
    fit = SidebandFit(h, X[100], inner=3, outer=15, degree=2, method="chi2")
    i = np.arange(85, 116)
    side = i[np.abs(i - 100) > 3]
    p, cov = np.polyfit(X[side] - X[100], h.counts[side], 2, w=1 / h.errors[side], cov="unscaled")
    # The fit uses averages over the bins: for a parabola they differ by a constant
    window = X[97:104] - X[100]
    J = np.vander(window, 3).sum(axis=0)
    assert fit.n_background == pytest.approx(J @ p, rel=1e-9)
    assert fit.stat_error == pytest.approx(np.sqrt(J @ cov @ J), rel=1e-6)
    assert fit.ndf == 21


def test_poisson_matches_histogram_fit():
    # Without a window HistogramFit does the same fit, with a general minimizer
    from physanalysis import pol2
    h = spectrum(np.full(X.size, 12.0) + 40 * (X - 0.75))
    fit = SidebandFit(h, X[100], inner=0, outer=20, degree=2)
    rest = Histogram1D(counts=h.counts[80:121], edges=EDGES[80:122])
    rest.counts[20] = fit.background.counts[0]       # a point on the curve changes nothing
    rest.sumw2[20] = rest.counts[20]
    reference = rest.Fit(pol2, method="poisson")
    assert fit.background.counts[0] == pytest.approx(reference._predict(reference.parameters)[20], rel=1e-4)


def test_exact_background_is_recovered():
    truth = 2000 + 3000 * (X - 0.75) ** 2
    h = Histogram1D(counts=truth, edges=EDGES)
    fit = SidebandFit(h, X[120], degree=2)
    assert fit.n_background == pytest.approx(truth[117:124].sum(), rel=1e-7)
    assert fit.model_error == pytest.approx(0, abs=1e-3)
    assert fit.significance == pytest.approx(0, abs=1e-3)


def test_signal_in_the_window_does_not_change_the_background():
    h = spectrum(np.full(X.size, 500.0))
    before = SidebandFit(h, X[100])
    peak = h.copy()
    peak.counts[97:104] += 300
    peak.sumw2[97:104] += 300
    after = SidebandFit(peak, X[100])
    assert after.n_background == before.n_background
    assert after.significance > before.significance + 10


def test_window_in_units_of_resolution_and_of_bins():
    h = spectrum(np.full(X.size, 500.0))
    a = SidebandFit(h, X[100], inner=3, outer=15)
    b = SidebandFit(h, X[100], inner=1.5, outer=7.5, resolution=0.004)
    assert a.data.n_bins == b.data.n_bins == 7
    assert a.n_background == pytest.approx(b.n_background)
    # Rounding of the centers must not change the number of bins
    assert {f.data.n_bins for f in sideband_scan(h, degree=1, one_sided=False)} == {7}


def test_errors_of_the_window():
    fit = SidebandFit(spectrum(np.full(X.size, 500.0)), X[100])
    assert fit.error == pytest.approx(np.sqrt(fit.covariance.sum()))
    assert fit.error == pytest.approx(np.hypot(fit.stat_error, fit.model_error))
    assert fit.background.errors == pytest.approx(np.sqrt(np.diag(fit.covariance)))
    # Neighbouring bins are correlated: the sum in quadrature is too small
    assert fit.error > 1.5 * np.sqrt(np.sum(np.diag(fit.covariance)))
    x, y, low, high = fit.confidence_band(level=0.95)
    assert x.size == 31
    assert (high - y)[15] == pytest.approx(1.959964 * fit.background.errors[3], rel=1e-6)


@pytest.mark.parametrize("truth", [
    1300 - 900 * (X - 0.75) + 16000 * (X - 0.75) ** 2,
    3000 * np.exp(-(X - 0.5) / 0.12),
])
@pytest.mark.filterwarnings("ignore:The sideband fit")
def test_coverage(truth):
    rng = np.random.default_rng(2)
    inside, z = 0, []
    for _ in range(600):
        i = rng.integers(16, 224)
        fit = SidebandFit(Histogram1D(counts=rng.poisson(truth), edges=EDGES), X[i])
        inside += abs(fit.n_background - truth[i - 3:i + 4].sum()) < fit.error
        z.append(fit.significance)
    assert 0.62 < inside / 600 < 0.88
    assert 0.85 < np.std(z) < 1.1


def test_degree_selection():
    curved = spectrum(5000 + 3e6 * (X - 0.75) ** 2)
    assert SidebandFit(curved, X[119]).degree >= 2
    fit = SidebandFit(curved, X[119], degree=(0, 1, 2), selection="chi2")
    assert fit.degree == min(fit.candidates, key=lambda c: abs(c.chi2 / c.ndf - 1)).degree


@pytest.mark.filterwarnings("ignore:The sideband fit")
def test_shape_multiplies_the_polynomial():
    def omega(x):
        return 1 + 6.37 * (x - 0.7829) * np.exp(-0.5 * ((x - 0.7829) / 0.0061) ** 2)

    h = Histogram1D(counts=1e6 * omega(X), edges=EDGES)
    i = int(np.argmin(np.abs(X - 0.777)))
    truth = h.counts[i - 3:i + 4].sum()
    with_shape = SidebandFit(h, X[i], degree=1, shape=omega)
    without = SidebandFit(h, X[i], degree=1)
    assert with_shape.n_background == pytest.approx(truth, rel=1e-3)
    assert abs(with_shape.n_background - truth) < 0.1 * abs(without.n_background - truth)


def test_weighted_histograms_use_chi2():
    h = spectrum(np.full(X.size, 500.0)).scale(0.5)
    assert SidebandFit(h, X[100]).method == "chi2"


def test_works_with_cls_limit():
    fit = SidebandFit(spectrum(np.full(X.size, 500.0)), X[100])
    signal = np.exp(-0.5 * ((fit.data.centers - X[100]) / 0.002) ** 2)
    signal = Histogram1D(counts=signal / signal.sum(), edges=fit.data.edges)
    free = cls_limit(fit.data, fit.background, signal)
    limit = cls_limit(fit.data, fit.background, signal, background_error=fit.relative_error)
    assert limit.expected > free.expected


def test_scan(tmp_path):
    h = spectrum(np.full(X.size, 500.0))
    scan = sideband_scan(h, outer=10, xmin=0.6, xmax=0.7, one_sided=False)
    assert len(scan) == scan.center.size == len(scan.fits)
    assert scan.center[0] == pytest.approx(0.62, abs=0.0021)
    assert scan[0].n_background == scan.n_background[0]
    scan.save(tmp_path / "scan.txt")
    table = np.genfromtxt(tmp_path / "scan.txt", names=True)
    assert table["n_background"] == pytest.approx(scan.n_background, rel=1e-6)


def test_draw():
    pytest.importorskip("physcanvas")
    fit = SidebandFit(spectrum(np.full(X.size, 500.0)), X[100])
    ax = fit.Draw(label="data")
    assert ax.get_legend() is not None
    assert "chosen" in fit.report()


@pytest.mark.parametrize("center, options, message", [
    (2.0, {}, "outside"),
    (EDGES[0], {}, "both sides"),
    (X[100], {"inner": 5, "outer": 5}, "inner < outer"),
    (X[100], {"degree": 1.5}, "degree"),
    (X[100], {"degree": -1}, "degree"),
    (X[100], {"selection": "best"}, "selection"),
    (X[100], {"method": "odr"}, "method"),
    (X[100], {"resolution": 0}, "resolution"),
    (X[100], {"resolution": lambda x: float("nan")}, "resolution"),
    (X[100], {"min_bins": 0}, "min_bins"),
    (EDGES[100], {"inner": 0}, "increase inner"),
])
def test_invalid_arguments(center, options, message):
    with pytest.raises(ValueError, match=message):
        SidebandFit(spectrum(np.full(X.size, 500.0)), center, **options)


def test_too_few_bins_for_the_model_error():
    with pytest.raises(RuntimeError, match="wider"):
        SidebandFit(spectrum(np.full(X.size, 500.0)), X[100], inner=1, outer=3, degree=1)


def test_one_sideband_at_the_ends():
    truth = 5000 - 4000 * (X - 0.75)
    h = spectrum(truth)
    scan = sideband_scan(h, outer=12)
    b = scan.background
    assert np.array_equal(b.edges, h.edges)
    assert np.flatnonzero(scan.one_sided).tolist() == [0, 1, 2, 3, 236, 237, 238, 239]
    assert np.all(scan.degree[scan.one_sided] <= 3)
    assert np.median(b.errors[:4]) > 3 * np.median(b.errors[20:220])
    assert abs(np.mean((b.counts - truth)[20:220])) < 15
    assert not SidebandFit(h, X[100], one_sided=True).one_sided


def test_coverage_with_one_sideband():
    truth = 3000 * np.exp(-(X - 0.5) / 0.12)
    rng = np.random.default_rng(3)
    inside = []
    for _ in range(60):
        h = Histogram1D(counts=rng.poisson(truth), edges=EDGES)
        for i in (0, 2, 237, 239):
            b = sideband_scan(h, centers=X[i]).background
            inside.append(abs(b.counts[0] - truth[i]) < b.errors[0])
    assert np.mean(inside) > 0.65


def test_background_needs_consecutive_bins():
    with pytest.raises(ValueError, match="consecutive"):
        sideband_scan(spectrum(np.full(X.size, 500.0)), centers=X[[100, 102]]).background


def test_resolution_as_a_function():
    h = spectrum(np.full(X.size, 500.0))
    scan = sideband_scan(h, lambda x: 0.004 * x)
    assert scan.resolution == pytest.approx(0.004 * X)
    assert scan[0].resolution < scan[-1].resolution
    one = SidebandFit(h, X[100], resolution=lambda x: 0.004 * x)
    same = SidebandFit(h, X[100], resolution=0.004 * X[100])
    assert one.n_background == same.n_background
    # The window contains the whole requested interval, at any position
    for center in np.linspace(X[100], X[101], 7):
        fit = SidebandFit(h, center, resolution=0.0013)
        assert fit.window[0] <= center - 3 * 0.0013 and fit.window[1] >= center + 3 * 0.0013


def test_narrow_signal_keeps_enough_sidebands():
    fit = SidebandFit(spectrum(np.full(X.size, 500.0)), X[100], resolution=0.0001)
    assert fit.data.n_bins == 1
    assert fit.confidence_band()[0].size == 1 + 2 * 9
    fit = SidebandFit(spectrum(np.full(X.size, 500.0)), X[100], resolution=0.0001, min_bins=12)
    assert fit.confidence_band()[0].size == 1 + 2 * 12


def test_poor_fits_are_reported():
    wavy = spectrum(20000 + 8000 * np.sin(X * 90))
    with pytest.warns(RuntimeWarning, match="poor"):
        SidebandFit(wavy, X[100], degree=1)
    with pytest.warns(RuntimeWarning, match="fits are poor") as record:
        sideband_scan(wavy, degree=1, xmin=0.7, xmax=0.8)
    assert len(record) == 1


def test_scan_report_and_draw():
    pytest.importorskip("physcanvas")
    scan = sideband_scan(spectrum(np.full(X.size, 500.0)), xmin=0.6, xmax=0.7)
    assert "One sideband" in scan.report()
    assert scan.Draw(label="data").get_legend() is not None


@pytest.mark.filterwarnings("ignore:.*poor")
def test_scan_with_very_few_events():
    truth = 100 * np.exp(-(X - 0.5) / 0.12)          # 2 events per bin at the end
    for seed in range(10):
        background = sideband_scan(spectrum(truth, seed)).background
        assert np.all(np.isfinite(background.errors))
