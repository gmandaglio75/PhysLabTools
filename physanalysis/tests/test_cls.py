"""CLs limits, compared with exact results and simulated experiments."""
import numpy as np
import pytest
from scipy import stats
from scipy.optimize import brentq

from physanalysis import Histogram1D, cls_limit, cls_test


def exact_limit(n, b, alpha):
    """Solution for a single bin, which needs only Poisson probabilities."""
    def excess(s):
        return stats.poisson.cdf(n, s + b) / stats.poisson.cdf(n, b) - alpha
    return brentq(excess, 0, 100 + 10 * n)


def peak(n_bins=20, width=2.0):
    x = np.arange(n_bins) - 0.5 * (n_bins - 1)
    shape = np.exp(-0.5 * (x / width) ** 2)
    return shape / shape.sum()


@pytest.mark.parametrize("n, b", [(0, 0), (0, 3), (3, 0), (5, 2.5), (6, 7.4), (100, 90), (40000, 40000)])
@pytest.mark.parametrize("level", [0.9, 0.95])
def test_single_bin_is_exact(n, b, level):
    result = cls_limit(n, b, 1, confidence_level=level)
    counts = stats.poisson.ppf(stats.norm.cdf([0, -1, 1, -2, 2]), b)
    expected = [exact_limit(m, b, 1 - level) for m in counts]
    assert result.observed == pytest.approx(exact_limit(n, b, 1 - level), rel=1e-5)
    np.testing.assert_allclose(
        [result.expected, *result.band_1sigma, *result.band_2sigma], expected, rtol=1e-5)


def test_no_events_gives_the_classic_limit():
    assert cls_limit(0, 5, 1).observed == pytest.approx(np.log(10), rel=1e-5)


def test_identical_bins_are_equivalent_to_one():
    many = cls_limit([3, 1, 2, 0], [1.5] * 4, [0.25] * 4)
    assert many.observed == pytest.approx(exact_limit(6, 6.0, 0.1), rel=1e-5)


@pytest.mark.parametrize("level, total, b_error, s_error", [
    (0.3, 5, 0, 0), (5, 20, 0, 0), (5, 20, 0.1, 0.1), (200, 120, 0.03, 0.1), (2, 10, 0.5, 0.5),
])
def test_confidence_levels_match_simulated_experiments(level, total, b_error, s_error):
    rng = np.random.default_rng(1)
    b = level * np.linspace(1.2, 0.8, 20)
    s = total * peak()
    data = rng.poisson(b)
    result = cls_test(data, b, s, background_error=b_error, signal_error=s_error)
    weights = np.log(1 + s / b)

    def scale(error):  # Gaussian, without negative values
        z = rng.normal(size=400000)
        factor = 1 + error * z[1 + error * z >= 0]
        return rng.choice(factor, 100000)[:, None]

    def probability(signal):
        toys = rng.poisson(scale(b_error) * b + scale(s_error) * signal)
        return np.mean(toys @ weights <= data @ weights + 1e-9)

    for value, signal in ((result.CLsb, s), (result.CLb, 0 * s)):
        error = np.sqrt(max(value * (1 - value), 1e-5) / 100000)
        assert abs(value - probability(signal)) < 4.5 * error + 5e-4
    assert result.CLs == pytest.approx(result.CLsb / result.CLb)


def test_gaussian_limit_with_many_events():
    b = np.full(20, 2000.0)
    result = cls_limit(None, b, peak())
    sigma = 1 / np.sqrt(np.sum(peak() ** 2 / b))
    expected = [
        sigma * (stats.norm.isf(0.1 * stats.norm.cdf(n)) + n) for n in (0, -1, 1, -2, 2)
    ]
    np.testing.assert_allclose(
        [result.expected, *result.band_1sigma, *result.band_2sigma], expected, rtol=0.03)
    assert result.observed is None and "Observed" not in result.report()


@pytest.mark.parametrize("true", [0.0, 8.0])
def test_coverage_is_at_least_the_confidence_level(true):
    rng = np.random.default_rng(2)
    b = np.full(20, 3.0)
    limits = [cls_limit(rng.poisson(b + true * peak()), b, peak()).observed for _ in range(120)]
    assert np.mean(np.array(limits) >= true) > 0.9 - 2.5 * np.sqrt(0.09 / 120)


def test_shape_information_and_errors_matter():
    b, data = np.full(20, 10.0), np.full(20, 10)
    shape = cls_limit(data, b, peak()).observed
    assert shape < cls_limit(200, 200, 1).observed
    assert cls_limit(data, b, peak(), background_error=0.1).observed > shape
    assert cls_limit(data, b, peak(), signal_error=0.2).observed > shape


def test_histograms_and_signal_normalization():
    edges = np.linspace(0, 10, 21)
    h, b, s = (Histogram1D(counts=c, edges=edges) for c in ([4] * 20, [4.2] * 20, peak()))
    limit = cls_limit(h, b, s)
    assert limit.observed == cls_limit(h.counts, b.counts, s.counts).observed
    assert cls_limit(h, b, s.scale(5)).observed == pytest.approx(limit.observed / 5, rel=1e-4)
    # the excluded signal has CLs equal to 1 - confidence level
    assert cls_test(h, b, s.scale(limit.observed)).CLs == pytest.approx(0.1, rel=1e-3)
    assert "90%" in limit.report() and "Observed" in limit.report()
    other = Histogram1D(counts=[4] * 20, edges=edges + 1)
    with pytest.raises(ValueError, match="same bins"):
        cls_limit(other, b, s)


@pytest.mark.parametrize("args, kwargs, message", [
    (([1, 2], [1], [1, 1]), {}, "same number"),
    (([1.5], [1], [1]), {}, "unweighted"),
    (([1], [-1], [1]), {}, "background"),
    (([1], [1], [0]), {}, "empty"),
    (([1], [1], [1]), {"confidence_level": 1}, "confidence_level"),
    (([1], [1], [1]), {"background_error": -0.1}, "background_error"),
    (([0], [100], [1]), {}, "far below"),
])
def test_invalid_input(args, kwargs, message):
    with pytest.raises(ValueError, match=message):
        cls_limit(*args, **kwargs)


def test_cls_test_needs_data():
    with pytest.raises(ValueError, match="data"):
        cls_test(None, 1, 1)
