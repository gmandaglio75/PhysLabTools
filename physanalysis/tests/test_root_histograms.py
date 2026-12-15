"""Histogram exchange with ROOT files."""
import numpy as np
import pytest

from physanalysis import Histogram1D, Histogram2D
from physanalysis.io import (
    histogram2d_from_root, histogram2d_to_root, histogram_from_root, histogram_to_root,
)

uproot = pytest.importorskip("uproot")


@pytest.mark.parametrize("bins", [
    {"bins": 8, "range": (-2, 2)},
    {"bins": [-2.0, -1.0, 0.5, 2.0]},
])
@pytest.mark.parametrize("weighted", [False, True])
def test_1d_roundtrip(tmp_path, bins, weighted):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1.5, 1000)
    h = Histogram1D(x, weights=rng.uniform(0.5, 1.5, 1000) if weighted else None, **bins)
    histogram_to_root(h, tmp_path / "h.root", "mass")
    back = histogram_from_root(tmp_path / "h.root", "mass")
    for name in ("counts", "errors", "edges", "underflow", "overflow",
                 "underflow_error", "overflow_error"):
        np.testing.assert_allclose(getattr(back, name), getattr(h, name), err_msg=name)
    assert h.underflow > 0 and h.overflow > 0
    assert back.total_entries == h.total_entries
    if not weighted:
        assert back.entries == h.entries
        assert back.underflow_entries == h.underflow_entries


@pytest.mark.parametrize("weighted", [False, True])
def test_2d_roundtrip(tmp_path, weighted):
    rng = np.random.default_rng(0)
    h = Histogram2D(
        rng.normal(0, 1, 500), rng.normal(1, 2, 500), bins=(3, 5),
        range=((-2, 2), (-3, 5)),
        weights=rng.uniform(0.5, 1.5, 500) if weighted else None,
    )
    histogram2d_to_root(h, tmp_path / "h.root")
    back = histogram2d_from_root(tmp_path / "h.root")
    for name in ("counts", "errors", "xedges", "yedges"):
        np.testing.assert_allclose(getattr(back, name), getattr(h, name), err_msg=name)
    assert back.entries == h.entries


def test_2d_axes_are_not_swapped(tmp_path):
    h = Histogram2D([0.5], [4.5], bins=(3, 5), range=((0, 3), (0, 5)))
    histogram2d_to_root(h, tmp_path / "h.root")
    with uproot.open(tmp_path / "h.root") as f:
        assert f["h2"].values()[0, 4] == 1.0
