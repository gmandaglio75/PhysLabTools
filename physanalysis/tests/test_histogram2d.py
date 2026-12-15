import numpy as np
import pytest

from physanalysis import Histogram1D, Histogram2D


def test_histogram2d_unweighted():
    h = Histogram2D([0.1, 0.2, 0.8], [0.1, 0.8, 0.8], bins=(2, 2), range=((0, 1), (0, 1)))
    np.testing.assert_array_equal(h.counts, [[1, 1], [0, 1]])
    np.testing.assert_array_equal(h.sumw2, h.counts)
    assert h.entries == 3


def test_histogram2d_weighted_sumw2():
    h = Histogram2D([0.1, 0.2, 0.8], [0.1, 0.8, 0.8], bins=(2, 2), range=((0, 1), (0, 1)), weights=[1, 2, 3])
    np.testing.assert_allclose(h.counts, [[1, 2], [0, 3]])
    np.testing.assert_allclose(h.sumw2, [[1, 4], [0, 9]])
    np.testing.assert_allclose(h.errors, np.sqrt(h.sumw2))
    assert h.sumw == pytest.approx(6)
    assert h.sumw2_total == pytest.approx(14)


def test_histogram2d_empty_and_fill():
    h = Histogram2D(bins=(2, 2), range=((0, 1), (0, 1)))
    result = h.fill([0.1, 0.8], [0.1, 0.8], weights=[2, 3])
    assert result is h
    np.testing.assert_allclose(h.counts, [[2, 0], [0, 3]])
    np.testing.assert_allclose(h.sumw2, [[4, 0], [0, 9]])
    assert h.entries == 2


def test_histogram2d_multiple_fill_matches_constructor():
    a = Histogram2D(bins=(2, 2), range=((0, 1), (0, 1)))
    a.fill([0.1], [0.1], weights=[2])
    a.fill([0.8], [0.8], weights=[3])
    b = Histogram2D([0.1, 0.8], [0.1, 0.8], bins=(2, 2), range=((0, 1), (0, 1)), weights=[2, 3])
    np.testing.assert_allclose(a.counts, b.counts)
    np.testing.assert_allclose(a.sumw2, b.sumw2)
    assert a.entries == b.entries


def test_histogram2d_geometry():
    h = Histogram2D(counts=np.zeros((2, 2)), xedges=[0, 1, 3], yedges=[0, 2, 5])
    np.testing.assert_allclose(h.xcenters, [0.5, 2])
    np.testing.assert_allclose(h.ycenters, [1, 3.5])
    np.testing.assert_allclose(h.xwidths, [1, 2])
    np.testing.assert_allclose(h.ywidths, [2, 3])
    np.testing.assert_allclose(h.bin_areas, [[2, 3], [4, 6]])


def test_histogram2d_scale():
    h = Histogram2D([0.1, 0.8], [0.1, 0.8], bins=(2, 2), range=((0, 1), (0, 1)), weights=[2, 3])
    s = h.scale(-2)
    np.testing.assert_allclose(s.counts, -2 * h.counts)
    np.testing.assert_allclose(s.sumw2, 4 * h.sumw2)
    np.testing.assert_allclose(h.counts, [[2, 0], [0, 3]])
    assert s.entries == h.entries


def test_histogram2d_scale_inplace():
    h = Histogram2D([0.1], [0.1], bins=(1, 1), range=((0, 1), (0, 1)), weights=[2])
    result = h.scale(3, inplace=True)
    assert result is h
    np.testing.assert_allclose(h.counts, [[6]])
    np.testing.assert_allclose(h.sumw2, [[36]])


def test_histogram2d_normalize():
    h = Histogram2D(counts=[[1, 2], [3, 4]], xedges=[0, 1, 2], yedges=[0, 1, 2], sumw2=[[1, 4], [9, 16]])
    n = h.normalize()
    assert n.sumw == pytest.approx(1)
    np.testing.assert_allclose(n.sumw2, h.sumw2 / 100)


def test_histogram2d_density_nonuniform():
    h = Histogram2D(counts=[[2, 4]], xedges=[0, 2], yedges=[0, 1, 3], sumw2=[[2, 4]])
    d = h.density()
    np.testing.assert_allclose(d.counts, [[1 / 6, 1 / 6]])
    assert d.integral(area=True) == pytest.approx(1)
    np.testing.assert_allclose(d.sumw2, [[2 / 144, 4 / 576]])


def test_histogram2d_copy_independent():
    h = Histogram2D(counts=[[1, 2]], xedges=[0, 1], yedges=[0, 1, 2], sumw2=[[3, 4]], entries=5)
    c = h.copy()
    c.counts[0, 0] = 99
    assert h.counts[0, 0] == 1
    assert c.entries == 5


def test_histogram2d_project_x():
    h = Histogram2D(counts=[[1, 2], [3, 4]], xedges=[0, 1, 2], yedges=[0, 1, 2], sumw2=[[5, 6], [7, 8]], entries=10)
    p = h.project_x()
    assert isinstance(p, Histogram1D)
    np.testing.assert_allclose(p.counts, [3, 7])
    np.testing.assert_allclose(p.sumw2, [11, 15])
    np.testing.assert_allclose(p.edges, [0, 1, 2])
    assert p.entries == 10


def test_histogram2d_project_y():
    h = Histogram2D(counts=[[1, 2], [3, 4]], xedges=[0, 1, 2], yedges=[0, 1, 2], sumw2=[[5, 6], [7, 8]], entries=10)
    p = h.project_y()
    assert isinstance(p, Histogram1D)
    np.testing.assert_allclose(p.counts, [4, 6])
    np.testing.assert_allclose(p.sumw2, [12, 14])
    assert p.entries == 10


def test_histogram2d_addition():
    h1 = Histogram2D(counts=[[1, 2]], xedges=[0, 1], yedges=[0, 1, 2], sumw2=[[3, 4]], entries=2)
    h2 = Histogram2D(counts=[[5, 6]], xedges=[0, 1], yedges=[0, 1, 2], sumw2=[[7, 8]], entries=3)
    r = h1 + h2
    np.testing.assert_allclose(r.counts, [[6, 8]])
    np.testing.assert_allclose(r.sumw2, [[10, 12]])
    assert r.entries == 5


def test_histogram2d_subtraction_variances_add():
    h1 = Histogram2D(counts=[[5, 6]], xedges=[0, 1], yedges=[0, 1, 2], sumw2=[[7, 8]], entries=2)
    h2 = Histogram2D(counts=[[1, 2]], xedges=[0, 1], yedges=[0, 1, 2], sumw2=[[3, 4]], entries=3)
    r = h1 - h2
    np.testing.assert_allclose(r.counts, [[4, 4]])
    np.testing.assert_allclose(r.sumw2, [[10, 12]])


def test_histogram2d_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="same shape"):
        Histogram2D([0.1, 0.2], [0.1], bins=(2, 2), range=((0, 1), (0, 1)))


def test_histogram2d_rejects_weight_mismatch():
    with pytest.raises(ValueError, match="same shape"):
        Histogram2D([0.1, 0.2], [0.1, 0.2], bins=(2, 2), range=((0, 1), (0, 1)), weights=[1])


def test_histogram2d_empty_integer_bins_require_range():
    with pytest.raises(ValueError, match="range"):
        Histogram2D(bins=(2, 2))


def test_histogram2d_explicit_edges_empty():
    h = Histogram2D(bins=([0, 1, 3], [0, 2, 5]))
    assert h.shape == (2, 2)
    np.testing.assert_array_equal(h.counts, np.zeros((2, 2)))


def test_histogram2d_normalize_empty_rejected():
    h = Histogram2D(bins=(2, 2), range=((0, 1), (0, 1)))
    with pytest.raises(ValueError, match="empty|non-positive"):
        h.normalize()


def test_histogram2d_density_empty_rejected():
    h = Histogram2D(bins=(2, 2), range=((0, 1), (0, 1)))
    with pytest.raises(ValueError, match="empty|non-positive"):
        h.density()
