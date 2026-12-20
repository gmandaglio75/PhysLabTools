"""Background, search and fit of peaks, checked with toy spectra of known content."""
import warnings

import numpy as np
import pytest

from physanalysis import Histogram1D, PeakFit, PeakSearch, snip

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
