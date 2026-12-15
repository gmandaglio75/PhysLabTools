import numpy as np
import pytest

from physanalysis import Histogram1D, HistogramOperations


def test_histogram_operations_sum_difference():
    op = HistogramOperations([10, 20], [5, 8])
    values, errors = op.sum()
    assert np.array_equal(values, [15, 28])
    assert np.allclose(errors, np.sqrt([15, 28]))
    values, errors = op.difference()
    assert np.array_equal(values, [5, 12])
    assert np.allclose(errors, np.sqrt([15, 28]))


def test_histogram_ratio_poisson_and_zero_denominator():
    values, errors = HistogramOperations([10, 0], [20, 0]).ratio()
    assert values[0] == pytest.approx(0.5)
    assert errors[0] > 0
    assert np.isnan(values[1]) and np.isnan(errors[1])


def test_histogram_ratio_binomial():
    values, errors = HistogramOperations([40, 60], [100, 100]).ratio("binomial")
    assert np.allclose(values, [0.4, 0.6])
    assert np.allclose(errors, np.sqrt(values * (1 - values) / 100))


def test_histogram1d_properties_and_normalization():
    h = Histogram1D(np.arange(10), bins=5, range=(0, 10))
    assert h.entries == 10
    assert np.allclose(h.widths, 2)
    normalized = h.normalize()
    assert normalized.integral() == pytest.approx(1.0)
    density = h.density()
    assert density.integral(width=True) == pytest.approx(1.0)
    assert h.entries == 10  # non destructive by default


def test_histogram1d_object_arithmetic():
    edges = np.array([0, 1, 2], dtype=float)
    h1 = Histogram1D(counts=[10, 20], edges=edges)
    h2 = Histogram1D(counts=[5, 8], edges=edges)
    hsum = h1 + h2
    hdiff = h1 - h2
    hratio = h1 / h2
    assert isinstance(hsum, Histogram1D)
    assert np.array_equal(hsum.counts, [15, 28])
    assert np.array_equal(hdiff.counts, [5, 12])
    assert np.allclose(hratio.counts, [2.0, 2.5])


def test_histogram1d_rejects_incompatible_edges():
    h1 = Histogram1D(counts=[1, 2], edges=[0, 1, 2])
    h2 = Histogram1D(counts=[1, 2], edges=[0, 2, 4])
    with pytest.raises(ValueError):
        _ = h1 + h2

# ============================================================
# Weighted Histogram1D and sumw2
# ============================================================


def test_weighted_histogram_counts():
    """Bin contents must equal the sum of event weights."""

    x = np.array([
        0.2,
        0.3,
        0.8,
    ])

    weights = np.array([
        0.5,
        2.0,
        1.5,
    ])

    hist = Histogram1D(
        x,
        bins=1,
        range=(0.0, 1.0),
        weights=weights,
    )

    np.testing.assert_allclose(
        hist.counts,
        [4.0],
    )


def test_weighted_histogram_sumw2():
    """sumw2 must contain the sum of squared weights."""

    x = np.array([
        0.2,
        0.3,
        0.8,
    ])

    weights = np.array([
        0.5,
        2.0,
        1.5,
    ])

    hist = Histogram1D(
        x,
        bins=1,
        range=(0.0, 1.0),
        weights=weights,
    )

    # 0.5**2 + 2.0**2 + 1.5**2 = 6.5

    np.testing.assert_allclose(
        hist.sumw2,
        [6.5],
    )


def test_weighted_histogram_errors():
    """Bin errors must be sqrt(sumw2)."""

    x = np.array([
        0.2,
        0.3,
        0.8,
    ])

    weights = np.array([
        0.5,
        2.0,
        1.5,
    ])

    hist = Histogram1D(
        x,
        bins=1,
        range=(0.0, 1.0),
        weights=weights,
    )

    np.testing.assert_allclose(
        hist.errors,
        [np.sqrt(6.5)],
    )


def test_weighted_histogram_entries_and_sumw():
    """
    entries counts events, while sumw is the sum
    of their weights.
    """

    x = np.array([
        0.2,
        0.3,
        0.8,
    ])

    weights = np.array([
        0.5,
        2.0,
        1.5,
    ])

    hist = Histogram1D(
        x,
        bins=1,
        range=(0.0, 1.0),
        weights=weights,
    )

    assert hist.entries == 3
    assert hist.sumw == pytest.approx(4.0)
    assert hist.sumw2_total == pytest.approx(6.5)


def test_unweighted_histogram_sumw2_equals_counts():
    """
    For unit weights, sumw2 must reduce to ordinary
    Poisson counting statistics.
    """

    x = np.array([
        0.1,
        0.2,
        0.6,
        0.7,
        0.8,
    ])

    hist = Histogram1D(
        x,
        bins=2,
        range=(0.0, 1.0),
    )

    np.testing.assert_allclose(
        hist.sumw2,
        hist.counts,
    )

    np.testing.assert_allclose(
        hist.errors,
        np.sqrt(hist.counts),
    )


def test_weighted_histogram_multiple_bins():
    """weights and sumw2 must be accumulated independently."""

    x = np.array([
        0.1,
        0.2,
        0.6,
        0.7,
    ])

    weights = np.array([
        1.0,
        2.0,
        3.0,
        4.0,
    ])

    hist = Histogram1D(
        x,
        bins=2,
        range=(0.0, 1.0),
        weights=weights,
    )

    # Bin 1:
    # sumw  = 1 + 2 = 3
    # sumw2 = 1^2 + 2^2 = 5
    #
    # Bin 2:
    # sumw  = 3 + 4 = 7
    # sumw2 = 3^2 + 4^2 = 25

    np.testing.assert_allclose(
        hist.counts,
        [3.0, 7.0],
    )

    np.testing.assert_allclose(
        hist.sumw2,
        [5.0, 25.0],
    )

    np.testing.assert_allclose(
        hist.errors,
        [
            np.sqrt(5.0),
            5.0,
        ],
    )


def test_weighted_histogram_copy():
    """copy() must preserve weighted statistics."""

    x = np.array([
        0.1,
        0.2,
        0.6,
        0.7,
    ])

    weights = np.array([
        1.0,
        2.0,
        3.0,
        4.0,
    ])

    hist = Histogram1D(
        x,
        bins=2,
        range=(0.0, 1.0),
        weights=weights,
    )

    copied = hist.copy()

    np.testing.assert_array_equal(
        copied.counts,
        hist.counts,
    )

    np.testing.assert_array_equal(
        copied.sumw2,
        hist.sumw2,
    )

    np.testing.assert_array_equal(
        copied.errors,
        hist.errors,
    )

    assert copied.entries == hist.entries
    assert copied.sumw == hist.sumw

    # Must be an independent copy.
    copied.counts[0] = 999.0

    assert hist.counts[0] != 999.0


def test_weighted_histogram_addition():
    """
    Independent histograms add both contents
    and variances.
    """

    h1 = Histogram1D(
        [0.2, 0.3],
        bins=1,
        range=(0.0, 1.0),
        weights=[1.0, 2.0],
    )

    h2 = Histogram1D(
        [0.4, 0.6],
        bins=1,
        range=(0.0, 1.0),
        weights=[3.0, 4.0],
    )

    result = h1 + h2

    # sumw = 1 + 2 + 3 + 4 = 10
    np.testing.assert_allclose(
        result.counts,
        [10.0],
    )

    # Variances add:
    # 1^2 + 2^2 + 3^2 + 4^2 = 30
    np.testing.assert_allclose(
        result.sumw2,
        [30.0],
    )

    np.testing.assert_allclose(
        result.errors,
        [np.sqrt(30.0)],
    )


def test_weighted_histogram_subtraction():
    """
    When independent histograms are subtracted,
    their variances still add.
    """

    h1 = Histogram1D(
        [0.2, 0.3],
        bins=1,
        range=(0.0, 1.0),
        weights=[3.0, 4.0],
    )

    h2 = Histogram1D(
        [0.4, 0.6],
        bins=1,
        range=(0.0, 1.0),
        weights=[1.0, 2.0],
    )

    result = h1 - h2

    # counts:
    # (3 + 4) - (1 + 2) = 4
    np.testing.assert_allclose(
        result.counts,
        [4.0],
    )

    # Variance:
    # 3^2 + 4^2 + 1^2 + 2^2 = 30
    np.testing.assert_allclose(
        result.sumw2,
        [30.0],
    )


def test_weighted_histogram_normalization():
    """Normalization must propagate sumw2 correctly."""

    x = np.array([
        0.1,
        0.2,
        0.6,
        0.7,
    ])

    weights = np.array([
        1.0,
        2.0,
        3.0,
        4.0,
    ])

    hist = Histogram1D(
        x,
        bins=2,
        range=(0.0, 1.0),
        weights=weights,
    )

    normalized = hist.normalize()

    # Original:
    #
    # counts = [3, 7]
    # sumw2  = [5, 25]
    #
    # normalization = 10

    np.testing.assert_allclose(
        normalized.counts,
        [0.3, 0.7],
    )

    np.testing.assert_allclose(
        normalized.sumw2,
        [
            5.0 / 100.0,
            25.0 / 100.0,
        ],
    )

    np.testing.assert_allclose(
        normalized.errors,
        [
            np.sqrt(5.0) / 10.0,
            5.0 / 10.0,
        ],
    )

    assert normalized.sumw == pytest.approx(1.0)


def test_weight_shape_mismatch():
    """weights must have the same shape as data."""

    x = np.array([
        0.1,
        0.2,
        0.3,
    ])

    weights = np.array([
        1.0,
        2.0,
    ])

    with pytest.raises(
        ValueError,
        match="same shape",
    ):
        Histogram1D(
            x,
            bins=10,
            weights=weights,
        )


def test_nonfinite_weights_rejected():
    """NaN and infinite weights must be rejected."""

    x = np.array([
        0.1,
        0.2,
        0.3,
    ])

    weights = np.array([
        1.0,
        np.nan,
        2.0,
    ])

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        Histogram1D(
            x,
            bins=10,
            weights=weights,
        )


def test_explicit_sumw2_constructor():
    """Existing binned histograms can supply sumw2."""

    counts = np.array([
        10.0,
        20.0,
    ])

    sumw2 = np.array([
        4.0,
        9.0,
    ])

    edges = np.array([
        0.0,
        1.0,
        2.0,
    ])

    hist = Histogram1D(
        counts=counts,
        edges=edges,
        sumw2=sumw2,
        entries=25,
    )

    np.testing.assert_array_equal(
        hist.counts,
        counts,
    )

    np.testing.assert_array_equal(
        hist.sumw2,
        sumw2,
    )

    np.testing.assert_allclose(
        hist.errors,
        [2.0, 3.0],
    )

    assert hist.entries == 25


def test_errors_constructor_sets_sumw2():
    """
    The legacy errors argument must initialize
    sumw2 as errors squared.
    """

    hist = Histogram1D(
        counts=[10.0, 20.0],
        edges=[0.0, 1.0, 2.0],
        errors=[2.0, 3.0],
    )

    np.testing.assert_allclose(
        hist.sumw2,
        [4.0, 9.0],
    )

    np.testing.assert_allclose(
        hist.errors,
        [2.0, 3.0],
    )


def test_errors_and_sumw2_are_mutually_exclusive():
    """errors and sumw2 cannot both be specified."""

    with pytest.raises(
        ValueError,
        match="either errors or sumw2",
    ):
        Histogram1D(
            counts=[10.0],
            edges=[0.0, 1.0],
            errors=[2.0],
            sumw2=[4.0],
        )

# ============================================================
# Histogram1D incremental fill
# ============================================================


def test_empty_histogram_with_integer_bins():
    """An empty histogram can be created from bins and range."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    np.testing.assert_array_equal(
        hist.counts,
        [0.0, 0.0],
    )

    np.testing.assert_array_equal(
        hist.sumw2,
        [0.0, 0.0],
    )

    np.testing.assert_array_equal(
        hist.edges,
        [0.0, 0.5, 1.0],
    )

    assert hist.entries == 0
    assert hist.sumw == 0.0


def test_empty_histogram_with_explicit_edges():
    """An empty histogram can use explicit bin edges."""

    hist = Histogram1D(
        bins=[0.0, 1.0, 3.0],
    )

    np.testing.assert_array_equal(
        hist.edges,
        [0.0, 1.0, 3.0],
    )

    np.testing.assert_array_equal(
        hist.counts,
        [0.0, 0.0],
    )

    np.testing.assert_array_equal(
        hist.sumw2,
        [0.0, 0.0],
    )


def test_empty_histogram_integer_bins_requires_range():
    """Empty integer-bin histograms require an explicit range."""

    with pytest.raises(
        ValueError,
        match="range must be supplied",
    ):
        Histogram1D(
            bins=10,
        )


def test_fill_unweighted():
    """Unweighted fill updates counts, sumw2 and entries."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    result = hist.fill(
        [0.1, 0.2, 0.6, 0.7, 0.8]
    )

    assert result is hist

    np.testing.assert_allclose(
        hist.counts,
        [2.0, 3.0],
    )

    np.testing.assert_allclose(
        hist.sumw2,
        [2.0, 3.0],
    )

    np.testing.assert_allclose(
        hist.errors,
        [
            np.sqrt(2.0),
            np.sqrt(3.0),
        ],
    )

    assert hist.entries == 5
    assert hist.sumw == pytest.approx(5.0)


def test_fill_weighted():
    """Weighted fill accumulates sumw and sumw2 separately."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    hist.fill(
        [0.1, 0.2, 0.6, 0.7],
        weights=[1.0, 2.0, 3.0, 4.0],
    )

    np.testing.assert_allclose(
        hist.counts,
        [3.0, 7.0],
    )

    np.testing.assert_allclose(
        hist.sumw2,
        [5.0, 25.0],
    )

    np.testing.assert_allclose(
        hist.errors,
        [
            np.sqrt(5.0),
            5.0,
        ],
    )

    assert hist.entries == 4
    assert hist.sumw == pytest.approx(10.0)
    assert hist.sumw2_total == pytest.approx(30.0)


def test_fill_multiple_calls():
    """Several fill calls must be equivalent to one combined fill."""

    incremental = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    incremental.fill(
        [0.1, 0.2],
        weights=[1.0, 2.0],
    )

    incremental.fill(
        [0.6, 0.7],
        weights=[3.0, 4.0],
    )

    combined = Histogram1D(
        [
            0.1,
            0.2,
            0.6,
            0.7,
        ],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
    )

    np.testing.assert_allclose(
        incremental.counts,
        combined.counts,
    )

    np.testing.assert_allclose(
        incremental.sumw2,
        combined.sumw2,
    )

    np.testing.assert_allclose(
        incremental.errors,
        combined.errors,
    )

    assert incremental.entries == combined.entries
    assert incremental.sumw == pytest.approx(
        combined.sumw
    )


def test_fill_mixed_weighted_and_unweighted():
    """
    Weighted and unweighted fills can be combined.

    An unweighted event contributes weight 1 and sumw2 1.
    """

    hist = Histogram1D(
        bins=1,
        range=(0.0, 1.0),
    )

    hist.fill(
        [0.2, 0.3]
    )

    hist.fill(
        [0.4, 0.5],
        weights=[2.0, 3.0],
    )

    # counts = 1 + 1 + 2 + 3 = 7
    np.testing.assert_allclose(
        hist.counts,
        [7.0],
    )

    # sumw2 = 1 + 1 + 4 + 9 = 15
    np.testing.assert_allclose(
        hist.sumw2,
        [15.0],
    )

    assert hist.entries == 4


def test_fill_scalar_unweighted():
    """A single scalar value can be entered."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    hist.fill(0.25)

    np.testing.assert_array_equal(
        hist.counts,
        [1.0, 0.0],
    )

    np.testing.assert_array_equal(
        hist.sumw2,
        [1.0, 0.0],
    )

    assert hist.entries == 1


def test_fill_scalar_weighted():
    """A scalar value can have a scalar weight."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    hist.fill(
        0.75,
        weights=2.5,
    )

    np.testing.assert_allclose(
        hist.counts,
        [0.0, 2.5],
    )

    np.testing.assert_allclose(
        hist.sumw2,
        [0.0, 6.25],
    )

    assert hist.entries == 1


def test_fill_negative_weights():
    """
    Negative event weights affect counts with their sign,
    while sumw2 receives the squared weights.
    """

    hist = Histogram1D(
        bins=1,
        range=(0.0, 1.0),
    )

    hist.fill(
        [0.2, 0.4],
        weights=[1.0, -0.5],
    )

    np.testing.assert_allclose(
        hist.counts,
        [0.5],
    )

    np.testing.assert_allclose(
        hist.sumw2,
        [1.25],
    )

    np.testing.assert_allclose(
        hist.errors,
        [np.sqrt(1.25)],
    )

    assert hist.entries == 2


def test_fill_zero_weights():
    """
    Zero-weight events count as entries but do not alter
    counts or sumw2.
    """

    hist = Histogram1D(
        bins=1,
        range=(0.0, 1.0),
    )

    hist.fill(
        [0.2, 0.4],
        weights=[0.0, 0.0],
    )

    np.testing.assert_array_equal(
        hist.counts,
        [0.0],
    )

    np.testing.assert_array_equal(
        hist.sumw2,
        [0.0],
    )

    assert hist.entries == 2


def test_fill_ignores_outside_range():
    """
    Values outside the histogram range are not counted
    as accepted entries.
    """

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    hist.fill(
        [-0.5, 0.2, 0.7, 1.5],
        weights=[10.0, 1.0, 2.0, 20.0],
    )

    np.testing.assert_allclose(
        hist.counts,
        [1.0, 2.0],
    )

    np.testing.assert_allclose(
        hist.sumw2,
        [1.0, 4.0],
    )

    assert hist.entries == 2


def test_fill_upper_edge_is_included():
    """
    NumPy histogram convention includes the rightmost edge
    in the final bin.
    """

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    hist.fill(1.0)

    np.testing.assert_array_equal(
        hist.counts,
        [0.0, 1.0],
    )

    assert hist.entries == 1


def test_fill_weight_shape_mismatch():
    """fill weights must have the same shape as values."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    with pytest.raises(
        ValueError,
        match="same shape",
    ):
        hist.fill(
            [0.1, 0.2, 0.3],
            weights=[1.0, 2.0],
        )


def test_fill_rejects_nonfinite_values():
    """fill rejects NaN and infinite sample values."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        hist.fill(
            [0.1, np.nan]
        )


def test_fill_rejects_nonfinite_weights():
    """fill rejects NaN and infinite event weights."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        hist.fill(
            [0.1, 0.2],
            weights=[
                1.0,
                np.inf,
            ],
        )


def test_fill_rejects_multidimensional_values():
    """fill accepts a one-dimensional sample only."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    with pytest.raises(
        ValueError,
        match="one-dimensional",
    ):
        hist.fill(
            [
                [0.1, 0.2],
                [0.3, 0.4],
            ]
        )


def test_fill_preserves_edges():
    """Filling must never change the histogram binning."""

    edges = np.array([
        0.0,
        0.2,
        0.5,
        1.0,
    ])

    hist = Histogram1D(
        bins=edges,
    )

    original_edges = hist.edges.copy()

    hist.fill(
        [0.1, 0.3, 0.8],
        weights=[1.0, 2.0, 3.0],
    )

    np.testing.assert_array_equal(
        hist.edges,
        original_edges,
    )

# ============================================================
# Histogram1D scale
# ============================================================


def test_scale_unweighted_histogram():
    """Scaling multiplies counts and variance correctly."""

    hist = Histogram1D(
        [0.1, 0.2, 0.6, 0.7],
        bins=2,
        range=(0.0, 1.0),
    )

    scaled = hist.scale(2.0)

    np.testing.assert_allclose(
        scaled.counts,
        [4.0, 4.0],
    )

    # Original sumw2 = [2, 2].
    # Scaling by 2 multiplies variance by 4.
    np.testing.assert_allclose(
        scaled.sumw2,
        [8.0, 8.0],
    )

    np.testing.assert_allclose(
        scaled.errors,
        [
            np.sqrt(8.0),
            np.sqrt(8.0),
        ],
    )


def test_scale_weighted_histogram():
    """Weighted histograms preserve the sumw2 scaling law."""

    hist = Histogram1D(
        [0.1, 0.2, 0.6, 0.7],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
    )

    scaled = hist.scale(3.0)

    # Original counts = [3, 7]
    np.testing.assert_allclose(
        scaled.counts,
        [9.0, 21.0],
    )

    # Original sumw2 = [5, 25].
    # scale(3) -> variance * 9.
    np.testing.assert_allclose(
        scaled.sumw2,
        [45.0, 225.0],
    )

    np.testing.assert_allclose(
        scaled.errors,
        [
            3.0 * np.sqrt(5.0),
            15.0,
        ],
    )


def test_scale_does_not_modify_original():
    """The default scale operation returns an independent copy."""

    hist = Histogram1D(
        [0.1, 0.2, 0.6],
        bins=2,
        range=(0.0, 1.0),
    )

    original_counts = hist.counts.copy()
    original_sumw2 = hist.sumw2.copy()

    scaled = hist.scale(2.0)

    np.testing.assert_array_equal(
        hist.counts,
        original_counts,
    )

    np.testing.assert_array_equal(
        hist.sumw2,
        original_sumw2,
    )

    assert scaled is not hist


def test_scale_inplace():
    """inplace=True modifies and returns the current histogram."""

    hist = Histogram1D(
        [0.1, 0.2, 0.6],
        bins=2,
        range=(0.0, 1.0),
    )

    original_counts = hist.counts.copy()
    original_sumw2 = hist.sumw2.copy()

    result = hist.scale(
        2.0,
        inplace=True,
    )

    assert result is hist

    np.testing.assert_allclose(
        hist.counts,
        2.0 * original_counts,
    )

    np.testing.assert_allclose(
        hist.sumw2,
        4.0 * original_sumw2,
    )


def test_scale_preserves_entries():
    """Scaling changes weights, not the number of events."""

    hist = Histogram1D(
        [0.1, 0.2, 0.6, 0.7],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
    )

    scaled = hist.scale(10.0)

    assert hist.entries == 4
    assert scaled.entries == 4


def test_scale_sumw():
    """Total sum of weights scales linearly."""

    hist = Histogram1D(
        [0.1, 0.2, 0.6, 0.7],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
    )

    scaled = hist.scale(2.5)

    assert scaled.sumw == pytest.approx(
        2.5 * hist.sumw
    )


def test_scale_sumw2_total():
    """Total sumw2 scales quadratically."""

    hist = Histogram1D(
        [0.1, 0.2, 0.6, 0.7],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
    )

    scaled = hist.scale(2.5)

    assert scaled.sumw2_total == pytest.approx(
        2.5**2 * hist.sumw2_total
    )


def test_scale_zero():
    """Scaling by zero removes contents and uncertainties."""

    hist = Histogram1D(
        [0.1, 0.2, 0.6],
        bins=2,
        range=(0.0, 1.0),
    )

    scaled = hist.scale(0.0)

    np.testing.assert_array_equal(
        scaled.counts,
        np.zeros(2),
    )

    np.testing.assert_array_equal(
        scaled.sumw2,
        np.zeros(2),
    )

    np.testing.assert_array_equal(
        scaled.errors,
        np.zeros(2),
    )

    # The original number of generated entries remains known.
    assert scaled.entries == 3


def test_scale_negative():
    """Negative scale factors preserve positive variances."""

    hist = Histogram1D(
        [0.1, 0.2],
        bins=1,
        range=(0.0, 1.0),
        weights=[
            1.0,
            2.0,
        ],
    )

    scaled = hist.scale(-2.0)

    # Original count = 3
    np.testing.assert_allclose(
        scaled.counts,
        [-6.0],
    )

    # Original variance = 1^2 + 2^2 = 5.
    np.testing.assert_allclose(
        scaled.sumw2,
        [20.0],
    )

    np.testing.assert_allclose(
        scaled.errors,
        [2.0 * np.sqrt(5.0)],
    )


@pytest.mark.parametrize(
    "factor",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_scale_rejects_nonfinite_factor(factor):
    """Non-finite scale factors are rejected."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        hist.scale(factor)


def test_scale_rejects_invalid_factor():
    """Non-numeric scale factors are rejected."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    with pytest.raises(
        ValueError,
        match="finite number",
    ):
        hist.scale("not-a-number")


def test_scale_rejects_boolean_factor():
    """Boolean values are not interpreted as numerical scales."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    with pytest.raises(
        ValueError,
        match="finite number",
    ):
        hist.scale(True)
# ============================================================
# Histogram1D normalization
# ============================================================


def test_normalize_sum_is_one():
    """normalize() makes the sum of bin contents equal to one."""

    hist = Histogram1D(
        [0.1, 0.2, 0.6, 0.7],
        bins=2,
        range=(0.0, 1.0),
    )

    normalized = hist.normalize()

    assert normalized.sumw == pytest.approx(
        1.0
    )

    assert normalized.integral() == pytest.approx(
        1.0
    )


def test_normalize_weighted():
    """Weighted histograms normalize using sum of weights."""

    hist = Histogram1D(
        [0.1, 0.2, 0.6, 0.7],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
    )

    normalized = hist.normalize()

    # Original contents: [3, 7]
    np.testing.assert_allclose(
        normalized.counts,
        [0.3, 0.7],
    )


def test_normalize_sumw2():
    """normalize() propagates sumw2 with norm squared."""

    hist = Histogram1D(
        [0.1, 0.2, 0.6, 0.7],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
    )

    normalized = hist.normalize()

    # counts = [3, 7]
    # sumw   = 10
    # sumw2  = [5, 25]

    np.testing.assert_allclose(
        normalized.sumw2,
        [
            5.0 / 100.0,
            25.0 / 100.0,
        ],
    )

    np.testing.assert_allclose(
        normalized.errors,
        [
            np.sqrt(5.0) / 10.0,
            5.0 / 10.0,
        ],
    )


def test_normalize_does_not_modify_original():

    hist = Histogram1D(
        [0.1, 0.2, 0.6],
        bins=2,
        range=(0.0, 1.0),
    )

    original = hist.counts.copy()

    normalized = hist.normalize()

    np.testing.assert_array_equal(
        hist.counts,
        original,
    )

    assert normalized is not hist


def test_normalize_inplace():

    hist = Histogram1D(
        [0.1, 0.2, 0.6],
        bins=2,
        range=(0.0, 1.0),
    )

    result = hist.normalize(
        inplace=True
    )

    assert result is hist

    assert hist.sumw == pytest.approx(
        1.0
    )


def test_normalize_preserves_entries():

    hist = Histogram1D(
        [0.1, 0.2, 0.6, 0.7],
        bins=2,
        range=(0.0, 1.0),
    )

    normalized = hist.normalize()

    assert normalized.entries == 4

# ============================================================
# Histogram1D density
# ============================================================


def test_density_integral_is_one():
    """
    density() makes the width-weighted integral equal to one.
    """

    hist = Histogram1D(
        [0.1, 0.2, 0.6, 0.7],
        bins=2,
        range=(0.0, 1.0),
    )

    density = hist.density()

    assert density.integral(
        width=True
    ) == pytest.approx(1.0)


def test_density_nonuniform_bins():
    """
    Density must divide each bin by its own width.
    """

    hist = Histogram1D(
        counts=[
            2.0,
            4.0,
        ],
        edges=[
            0.0,
            1.0,
            3.0,
        ],
    )

    density = hist.density()

    # sumw = 6
    #
    # widths = [1, 2]
    #
    # density:
    #
    # first  = 2 / (6*1) = 1/3
    # second = 4 / (6*2) = 1/3

    np.testing.assert_allclose(
        density.counts,
        [
            1.0 / 3.0,
            1.0 / 3.0,
        ],
    )

    assert density.integral(
        width=True
    ) == pytest.approx(1.0)


def test_density_nonuniform_sumw2():
    """
    Density variance scales with the square
    of the bin-specific normalization.
    """

    hist = Histogram1D(
        counts=[
            2.0,
            4.0,
        ],
        edges=[
            0.0,
            1.0,
            3.0,
        ],
        sumw2=[
            2.0,
            4.0,
        ],
    )

    density = hist.density()

    # norm = 6
    # widths = [1, 2]
    #
    # variance:
    #
    # bin 1: 2 / (6*1)^2 = 2/36
    # bin 2: 4 / (6*2)^2 = 4/144

    np.testing.assert_allclose(
        density.sumw2,
        [
            2.0 / 36.0,
            4.0 / 144.0,
        ],
    )


def test_density_uniform_bins():

    hist = Histogram1D(
        counts=[
            2.0,
            4.0,
        ],
        edges=[
            0.0,
            0.5,
            1.0,
        ],
    )

    density = hist.density()

    # norm = 6
    # width = 0.5
    #
    # [2/(6*0.5), 4/(6*0.5)]

    np.testing.assert_allclose(
        density.counts,
        [
            2.0 / 3.0,
            4.0 / 3.0,
        ],
    )

    assert density.integral(
        width=True
    ) == pytest.approx(1.0)


def test_density_weighted():
    """Density works correctly with weighted events."""

    hist = Histogram1D(
        [0.25, 1.5],
        bins=[
            0.0,
            1.0,
            3.0,
        ],
        weights=[
            2.0,
            4.0,
        ],
    )

    density = hist.density()

    np.testing.assert_allclose(
        density.counts,
        [
            1.0 / 3.0,
            1.0 / 3.0,
        ],
    )

    assert density.integral(
        width=True
    ) == pytest.approx(1.0)


def test_density_does_not_modify_original():

    hist = Histogram1D(
        counts=[
            2.0,
            4.0,
        ],
        edges=[
            0.0,
            1.0,
            3.0,
        ],
    )

    original_counts = (
        hist.counts.copy()
    )

    density = hist.density()

    np.testing.assert_array_equal(
        hist.counts,
        original_counts,
    )

    assert density is not hist


def test_density_inplace():

    hist = Histogram1D(
        counts=[
            2.0,
            4.0,
        ],
        edges=[
            0.0,
            1.0,
            3.0,
        ],
    )

    result = hist.density(
        inplace=True
    )

    assert result is hist

    assert hist.integral(
        width=True
    ) == pytest.approx(1.0)


def test_density_preserves_entries():

    hist = Histogram1D(
        [0.1, 0.2, 1.5],
        bins=[
            0.0,
            1.0,
            3.0,
        ],
    )

    density = hist.density()

    assert density.entries == 3
def test_normalize_empty_histogram_rejected():

    hist = Histogram1D(
        bins=10,
        range=(0.0, 1.0),
    )

    with pytest.raises(
        ValueError,
        match="empty|non-positive",
    ):
        hist.normalize()


def test_density_empty_histogram_rejected():

    hist = Histogram1D(
        bins=10,
        range=(0.0, 1.0),
    )

    with pytest.raises(
        ValueError,
        match="empty|non-positive",
    ):
        hist.density()


# ============================================================
# Histogram1D rebin
# ============================================================


def test_rebin_counts():
    """Adjacent bin contents are summed."""

    hist = Histogram1D(
        counts=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
        edges=[
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
        ],
    )

    rebinned = hist.rebin(2)

    np.testing.assert_allclose(
        rebinned.counts,
        [
            3.0,
            7.0,
        ],
    )

    np.testing.assert_allclose(
        rebinned.edges,
        [
            0.0,
            2.0,
            4.0,
        ],
    )


def test_rebin_sumw2():
    """
    Statistical variances of merged bins are added.
    """

    hist = Histogram1D(
        counts=[
            10.0,
            20.0,
            30.0,
            40.0,
        ],
        edges=[
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
        ],
        sumw2=[
            1.0,
            4.0,
            9.0,
            16.0,
        ],
    )

    rebinned = hist.rebin(2)

    np.testing.assert_allclose(
        rebinned.sumw2,
        [
            5.0,
            25.0,
        ],
    )

    np.testing.assert_allclose(
        rebinned.errors,
        [
            np.sqrt(5.0),
            5.0,
        ],
    )


def test_rebin_weighted_histogram():
    """rebin works with an event-weighted histogram."""

    hist = Histogram1D(
        [
            0.1,
            1.1,
            2.1,
            3.1,
        ],
        bins=4,
        range=(0.0, 4.0),
        weights=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
    )

    rebinned = hist.rebin(2)

    np.testing.assert_allclose(
        rebinned.counts,
        [
            3.0,
            7.0,
        ],
    )

    np.testing.assert_allclose(
        rebinned.sumw2,
        [
            5.0,
            25.0,
        ],
    )


def test_rebin_preserves_entries():
    """Rebinning does not change the event count."""

    hist = Histogram1D(
        [
            0.1,
            1.1,
            2.1,
            3.1,
        ],
        bins=4,
        range=(0.0, 4.0),
        weights=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
    )

    rebinned = hist.rebin(2)

    assert hist.entries == 4
    assert rebinned.entries == 4


def test_rebin_preserves_sumw():
    """Total sum of weights is conserved."""

    hist = Histogram1D(
        counts=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
        edges=[
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
        ],
    )

    rebinned = hist.rebin(2)

    assert rebinned.sumw == pytest.approx(
        hist.sumw
    )


def test_rebin_preserves_sumw2_total():
    """Total sum of squared weights is conserved."""

    hist = Histogram1D(
        counts=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
        edges=[
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
        ],
        sumw2=[
            2.0,
            5.0,
            10.0,
            17.0,
        ],
    )

    rebinned = hist.rebin(2)

    assert rebinned.sumw2_total == pytest.approx(
        hist.sumw2_total
    )


def test_rebin_nonuniform_bins():
    """Adjacent non-uniform bins can be merged."""

    hist = Histogram1D(
        counts=[
            1.0,
            2.0,
            3.0,
            4.0,
        ],
        edges=[
            0.0,
            1.0,
            3.0,
            6.0,
            10.0,
        ],
    )

    rebinned = hist.rebin(2)

    np.testing.assert_allclose(
        rebinned.edges,
        [
            0.0,
            3.0,
            10.0,
        ],
    )

    np.testing.assert_allclose(
        rebinned.widths,
        [
            3.0,
            7.0,
        ],
    )

    np.testing.assert_allclose(
        rebinned.counts,
        [
            3.0,
            7.0,
        ],
    )

# ============================================================
# Histogram1D underflow / overflow
# ============================================================


def test_flow_unweighted():
    """Underflow and overflow are recorded separately."""

    hist = Histogram1D(
        [-1.0, 0.2, 0.7, 2.0],
        bins=2,
        range=(0.0, 1.0),
    )

    np.testing.assert_allclose(
        hist.counts,
        [1.0, 1.0],
    )

    assert hist.underflow == pytest.approx(1.0)
    assert hist.overflow == pytest.approx(1.0)

    assert hist.underflow_entries == 1
    assert hist.overflow_entries == 1

    # Only regular-bin entries.
    assert hist.entries == 2

    # Regular + underflow + overflow.
    assert hist.total_entries == 4


def test_flow_weighted():
    """Flow contents are sums of event weights."""

    hist = Histogram1D(
        [-1.0, 0.2, 0.7, 2.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            10.0,
            1.0,
            2.0,
            20.0,
        ],
    )

    np.testing.assert_allclose(
        hist.counts,
        [1.0, 2.0],
    )

    assert hist.underflow == pytest.approx(10.0)
    assert hist.overflow == pytest.approx(20.0)


def test_flow_sumw2():
    """Flow variances are sums of squared weights."""

    hist = Histogram1D(
        [-1.0, 0.2, 2.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            3.0,
            1.0,
            4.0,
        ],
    )

    assert hist.underflow_sumw2 == pytest.approx(
        9.0
    )

    assert hist.overflow_sumw2 == pytest.approx(
        16.0
    )


def test_flow_errors():
    """Flow errors are sqrt(sumw2)."""

    hist = Histogram1D(
        [-1.0, 2.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            3.0,
            4.0,
        ],
    )

    assert hist.underflow_error == pytest.approx(
        3.0
    )

    assert hist.overflow_error == pytest.approx(
        4.0
    )


def test_flow_negative_weights():
    """
    Negative weights retain their sign in flow contents
    but contribute positively to flow sumw2.
    """

    hist = Histogram1D(
        [-1.0, -2.0, 2.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            2.0,
            -0.5,
            -3.0,
        ],
    )

    assert hist.underflow == pytest.approx(
        1.5
    )

    assert hist.underflow_sumw2 == pytest.approx(
        4.0 + 0.25
    )

    assert hist.overflow == pytest.approx(
        -3.0
    )

    assert hist.overflow_sumw2 == pytest.approx(
        9.0
    )


def test_fill_updates_flow():
    """Incremental fill updates underflow and overflow."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    hist.fill(
        [-1.0, 0.2, 2.0],
        weights=[
            3.0,
            1.0,
            4.0,
        ],
    )

    assert hist.underflow == pytest.approx(3.0)
    assert hist.overflow == pytest.approx(4.0)

    assert hist.underflow_sumw2 == pytest.approx(9.0)
    assert hist.overflow_sumw2 == pytest.approx(16.0)

    assert hist.entries == 1
    assert hist.total_entries == 3


def test_multiple_fill_accumulates_flow():
    """Several fill calls accumulate flow statistics."""

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    hist.fill(
        [-1.0, 2.0],
        weights=[
            2.0,
            3.0,
        ],
    )

    hist.fill(
        [-2.0, 3.0],
        weights=[
            4.0,
            5.0,
        ],
    )

    assert hist.underflow == pytest.approx(
        6.0
    )

    assert hist.overflow == pytest.approx(
        8.0
    )

    assert hist.underflow_sumw2 == pytest.approx(
        2.0**2 + 4.0**2
    )

    assert hist.overflow_sumw2 == pytest.approx(
        3.0**2 + 5.0**2
    )

    assert hist.underflow_entries == 2
    assert hist.overflow_entries == 2

    assert hist.entries == 0
    assert hist.total_entries == 4


def test_zero_weight_flow_counts_as_entry():
    """
    Zero-weight flow events count as entries despite
    contributing nothing to sumw and sumw2.
    """

    hist = Histogram1D(
        [-1.0, 2.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            0.0,
            0.0,
        ],
    )

    assert hist.underflow == 0.0
    assert hist.overflow == 0.0

    assert hist.underflow_sumw2 == 0.0
    assert hist.overflow_sumw2 == 0.0

    assert hist.underflow_entries == 1
    assert hist.overflow_entries == 1

    assert hist.total_entries == 2


def test_rightmost_edge_is_regular_bin():
    """
    The rightmost histogram edge belongs to the last bin,
    following numpy.histogram convention.
    """

    hist = Histogram1D(
        [1.0],
        bins=2,
        range=(0.0, 1.0),
    )

    np.testing.assert_allclose(
        hist.counts,
        [0.0, 1.0],
    )

    assert hist.overflow == 0.0
    assert hist.overflow_entries == 0

    assert hist.entries == 1
    assert hist.total_entries == 1


def test_left_edge_is_regular_bin():
    """The left edge belongs to the first regular bin."""

    hist = Histogram1D(
        [0.0],
        bins=2,
        range=(0.0, 1.0),
    )

    np.testing.assert_allclose(
        hist.counts,
        [1.0, 0.0],
    )

    assert hist.underflow == 0.0
    assert hist.underflow_entries == 0

    assert hist.entries == 1


def test_integral_excludes_flow_by_default():
    """The ordinary integral contains regular bins only."""

    hist = Histogram1D(
        [-1.0, 0.2, 0.7, 2.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            10.0,
            1.0,
            2.0,
            20.0,
        ],
    )

    assert hist.integral() == pytest.approx(
        3.0
    )


def test_integral_include_flow():
    """Integral can explicitly include underflow and overflow."""

    hist = Histogram1D(
        [-1.0, 0.2, 0.7, 2.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            10.0,
            1.0,
            2.0,
            20.0,
        ],
    )

    assert hist.integral(
        include_flow=True
    ) == pytest.approx(
        33.0
    )


def test_integral_width_and_flow_rejected():
    """
    Flow cannot participate in a width-weighted integral
    because flow bins have no finite width.
    """

    hist = Histogram1D(
        bins=2,
        range=(0.0, 1.0),
    )

    with pytest.raises(
        ValueError,
        match="width",
    ):
        hist.integral(
            width=True,
            include_flow=True,
        )


def test_copy_preserves_flow():
    """copy() preserves all flow bookkeeping."""

    hist = Histogram1D(
        [-1.0, 0.2, 2.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            2.0,
            1.0,
            3.0,
        ],
    )

    copied = hist.copy()

    assert copied.underflow == hist.underflow
    assert copied.overflow == hist.overflow

    assert (
        copied.underflow_sumw2
        == hist.underflow_sumw2
    )

    assert (
        copied.overflow_sumw2
        == hist.overflow_sumw2
    )

    assert (
        copied.underflow_entries
        == hist.underflow_entries
    )

    assert (
        copied.overflow_entries
        == hist.overflow_entries
    )

    assert copied.total_entries == hist.total_entries


def test_scale_preserves_and_scales_flow():
    """scale() applies the correct law to flow statistics."""

    hist = Histogram1D(
        [-1.0, 0.2, 2.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            2.0,
            1.0,
            3.0,
        ],
    )

    scaled = hist.scale(2.0)

    assert scaled.underflow == pytest.approx(
        4.0
    )

    assert scaled.overflow == pytest.approx(
        6.0
    )

    assert scaled.underflow_sumw2 == pytest.approx(
        16.0
    )

    assert scaled.overflow_sumw2 == pytest.approx(
        36.0
    )

    # Scaling weights does not alter event counts.
    assert scaled.total_entries == 3


def test_scale_negative_flow():
    """
    A negative global scale changes flow signs while
    variances remain positive.
    """

    hist = Histogram1D(
        [-1.0, 2.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            2.0,
            3.0,
        ],
    )

    scaled = hist.scale(-2.0)

    assert scaled.underflow == pytest.approx(
        -4.0
    )

    assert scaled.overflow == pytest.approx(
        -6.0
    )

    assert scaled.underflow_sumw2 == pytest.approx(
        16.0
    )

    assert scaled.overflow_sumw2 == pytest.approx(
        36.0
    )


def test_rebin_preserves_flow():
    """Rebinning preserves flow contents and bookkeeping."""

    hist = Histogram1D(
        [
            -1.0,
            0.2,
            1.2,
            2.2,
            3.2,
            5.0,
        ],
        bins=4,
        range=(0.0, 4.0),
        weights=[
            10.0,
            1.0,
            2.0,
            3.0,
            4.0,
            20.0,
        ],
    )

    rebinned = hist.rebin(2)

    assert rebinned.underflow == hist.underflow
    assert rebinned.overflow == hist.overflow

    assert (
        rebinned.underflow_sumw2
        == hist.underflow_sumw2
    )

    assert (
        rebinned.overflow_sumw2
        == hist.overflow_sumw2
    )

    assert (
        rebinned.total_entries
        == hist.total_entries
    )


def test_addition_combines_flow():
    """Histogram addition combines independent flow statistics."""

    h1 = Histogram1D(
        [-1.0, 0.2, 2.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            2.0,
            1.0,
            3.0,
        ],
    )

    h2 = Histogram1D(
        [-2.0, 0.3, 3.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            4.0,
            1.0,
            5.0,
        ],
    )

    result = h1 + h2

    assert result.underflow == pytest.approx(
        6.0
    )

    assert result.overflow == pytest.approx(
        8.0
    )

    assert result.underflow_sumw2 == pytest.approx(
        2.0**2 + 4.0**2
    )

    assert result.overflow_sumw2 == pytest.approx(
        3.0**2 + 5.0**2
    )


def test_subtraction_flow_variances_add():
    """
    Histogram subtraction subtracts flow contents,
    but independent flow variances add.
    """

    h1 = Histogram1D(
        [-1.0, 2.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            4.0,
            5.0,
        ],
    )

    h2 = Histogram1D(
        [-2.0, 3.0],
        bins=2,
        range=(0.0, 1.0),
        weights=[
            2.0,
            3.0,
        ],
    )

    result = h1 - h2

    assert result.underflow == pytest.approx(
        2.0
    )

    assert result.overflow == pytest.approx(
        2.0
    )

    assert result.underflow_sumw2 == pytest.approx(
        4.0**2 + 2.0**2
    )

    assert result.overflow_sumw2 == pytest.approx(
        5.0**2 + 3.0**2
    )
