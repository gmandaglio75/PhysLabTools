"""Serialization helpers for physlab histogram objects.

Provides thin wrappers that serialize ``Histogram1D`` and ``Histogram2D``
to NumPy NPZ files and, optionally, to ROOT files via uproot.

Standalone functions
--------------------
save_histogram(h, path)
load_histogram(path)
save_histogram2d(h, path)
load_histogram2d(path)

ROOT helpers (require the optional ``uproot`` dependency)
---------------------------------------------------------
histogram_to_root(h, filename, name)
histogram_from_root(filename, name)
histogram2d_to_root(h, filename, name)
histogram2d_from_root(filename, name)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Histogram1D  ←→  NPZ
# ---------------------------------------------------------------------------

def save_histogram(histogram, path: str | Path, *, compressed: bool = True) -> None:
    """Save a ``Histogram1D`` to a NumPy NPZ file.

    Parameters
    ----------
    histogram : Histogram1D
        The histogram to serialize.
    path : str or path-like
        Output file path (the ``.npz`` extension is added if absent).
    compressed : bool, default True
        Use ``numpy.savez_compressed``; set False for plain NPZ.
    """
    path = Path(path)
    _require_attr(histogram, ("counts", "edges", "sumw2"), "Histogram1D")

    payload = {
        "counts": np.asarray(histogram.counts, dtype=float),
        "edges": np.asarray(histogram.edges, dtype=float),
        "sumw2": np.asarray(histogram.sumw2, dtype=float),
        "_type": np.asarray("Histogram1D"),
        "_entries": np.asarray(
            getattr(histogram, "entries", int(np.sum(histogram.counts)))
        ),
    }

    _npz_save(path, payload, compressed)


def load_histogram(path: str | Path):
    """Load a ``Histogram1D`` from a NPZ file created by :func:`save_histogram`.

    Returns
    -------
    Histogram1D
    """
    from .histogram import Histogram1D

    path = Path(path)
    with np.load(path, allow_pickle=False) as f:
        _check_type(f, "Histogram1D", path)
        h = Histogram1D(
            counts=np.array(f["counts"], copy=True),
            edges=np.array(f["edges"], copy=True),
            sumw2=np.array(f["sumw2"], copy=True),
        )
        if "_entries" in f.files:
            h._entries = int(f["_entries"])
    return h


# ---------------------------------------------------------------------------
# Histogram2D  ←→  NPZ
# ---------------------------------------------------------------------------

def save_histogram2d(histogram, path: str | Path, *, compressed: bool = True) -> None:
    """Save a ``Histogram2D`` to a NumPy NPZ file."""
    path = Path(path)
    _require_attr(histogram, ("counts", "xedges", "yedges", "sumw2"), "Histogram2D")

    payload = {
        "counts": np.asarray(histogram.counts, dtype=float),
        "xedges": np.asarray(histogram.xedges, dtype=float),
        "yedges": np.asarray(histogram.yedges, dtype=float),
        "sumw2": np.asarray(histogram.sumw2, dtype=float),
        "_type": np.asarray("Histogram2D"),
        "_entries": np.asarray(
            getattr(histogram, "entries", int(np.sum(histogram.counts)))
        ),
    }

    _npz_save(path, payload, compressed)


def load_histogram2d(path: str | Path):
    """Load a ``Histogram2D`` from a NPZ file created by :func:`save_histogram2d`."""
    from .histogram2d import Histogram2D

    path = Path(path)
    with np.load(path, allow_pickle=False) as f:
        _check_type(f, "Histogram2D", path)
        h = Histogram2D(
            counts=np.array(f["counts"], copy=True),
            xedges=np.array(f["xedges"], copy=True),
            yedges=np.array(f["yedges"], copy=True),
            sumw2=np.array(f["sumw2"], copy=True),
        )
        if "_entries" in f.files:
            h._entries = int(f["_entries"])
    return h


# ---------------------------------------------------------------------------
# ROOT helpers
# ---------------------------------------------------------------------------

def _import_uproot():
    try:
        import uproot
        return uproot
    except ImportError as exc:
        raise ImportError(
            "ROOT I/O requires the optional dependency 'uproot'.\n"
            "Install it with:  pip install physlab[root]"
        ) from exc


def histogram_to_root(histogram, filename: str | Path, name: str = "h") -> None:
    """Write a ``Histogram1D`` to a ROOT file as a TH1D.

    Parameters
    ----------
    histogram : Histogram1D
    filename : str or path-like
        Output ``.root`` file (created or overwritten).
    name : str, default "h"
        ROOT object name inside the file.
    """
    uproot = _import_uproot()
    _require_attr(histogram, ("counts", "edges"), "Histogram1D")

    counts = np.asarray(histogram.counts, dtype=float)
    edges = np.asarray(histogram.edges, dtype=float)
    errors = np.asarray(
        getattr(histogram, "errors", np.sqrt(np.abs(counts))), dtype=float
    )

    # uproot writable TH1D: (flow_lo, bin_0, ..., bin_n, flow_hi)
    n = len(counts)
    full_counts = np.zeros(n + 2, dtype=float)
    full_counts[1:-1] = counts
    full_errors = np.zeros(n + 2, dtype=float)
    full_errors[1:-1] = errors

    with uproot.recreate(filename) as f:
        f[name] = uproot.writing.identify.writable_histogram(
            (full_counts, edges, full_errors)
        )


def histogram_from_root(filename: str | Path, name: str = "h"):
    """Read a TH1 from a ROOT file as a ``Histogram1D``."""
    from .histogram import Histogram1D
    uproot = _import_uproot()

    with uproot.open(filename) as f:
        h = f[name]
        counts, edges = h.to_numpy()
        errors = h.errors()

    return Histogram1D(counts=counts, edges=edges, errors=errors)


def histogram2d_to_root(histogram, filename: str | Path, name: str = "h2") -> None:
    """Write a ``Histogram2D`` to a ROOT file as a TH2D."""
    uproot = _import_uproot()
    _require_attr(histogram, ("counts", "xedges", "yedges"), "Histogram2D")

    counts = np.asarray(histogram.counts, dtype=float)
    xedges = np.asarray(histogram.xedges, dtype=float)
    yedges = np.asarray(histogram.yedges, dtype=float)

    with uproot.recreate(filename) as f:
        f[name] = uproot.writing.identify.writable_histogram(
            (counts.T, xedges, yedges)  # ROOT stores column-major
        )


def histogram2d_from_root(filename: str | Path, name: str = "h2"):
    """Read a TH2 from a ROOT file as a ``Histogram2D``."""
    from .histogram2d import Histogram2D
    uproot = _import_uproot()

    with uproot.open(filename) as f:
        h = f[name]
        counts, xedges, yedges = h.to_numpy()

    return Histogram2D(counts=counts, xedges=xedges, yedges=yedges)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _require_attr(obj, attrs, typename):
    for a in attrs:
        if not hasattr(obj, a):
            raise TypeError(f"Expected a {typename} but object has no attribute '{a}'.")


def _npz_save(path, payload, compressed):
    save = np.savez_compressed if compressed else np.savez
    save(path, **payload)


def _check_type(archive, expected, path):
    if "_type" not in archive.files:
        return  # Legacy file without type tag: proceed optimistically
    actual = str(archive["_type"])
    if actual != expected:
        raise ValueError(
            f"File '{path}' contains a {actual}, expected {expected}."
        )


__all__ = [
    "save_histogram",
    "load_histogram",
    "save_histogram2d",
    "load_histogram2d",
    "histogram_to_root",
    "histogram_from_root",
    "histogram2d_to_root",
    "histogram2d_from_root",
]
