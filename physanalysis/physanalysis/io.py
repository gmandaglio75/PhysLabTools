"""Serialization helpers for physanalysis histogram objects.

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

# Underflow and overflow information, in the order stored in the NPZ file.
_FLOW_FIELDS = (
    "underflow", "overflow", "underflow_sumw2", "overflow_sumw2",
    "underflow_entries", "overflow_entries",
)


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
        "_flow": np.asarray(
            [getattr(histogram, name, 0.0) for name in _FLOW_FIELDS], dtype=float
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
        if "_flow" in f.files:  # absent in files written by older versions
            for name, value in zip(_FLOW_FIELDS, f["_flow"]):
                value = int(value) if name.endswith("_entries") else float(value)
                setattr(h, f"_{name}", value)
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
            "Install it with:  pip install physanalysis[root]"
        ) from exc


def _root_axis(uproot, edges, name):
    """ROOT axis; edges are stored explicitly only when bins are not uniform."""
    n_bins = edges.size - 1
    uniform = np.linspace(edges[0], edges[-1], edges.size)
    tolerance = 1e-12 * max(abs(edges[0]), abs(edges[-1]))
    is_uniform = np.allclose(edges, uniform, rtol=0.0, atol=tolerance)
    return uproot.writing.identify.to_TAxis(
        fName=name, fTitle="", fNbins=n_bins,
        fXmin=float(edges[0]), fXmax=float(edges[-1]),
        fXbins=None if is_uniform else edges,
    )


def _effective_entries(sumw, sumw2):
    """Number of entries, exact for unit weights and estimated otherwise."""
    return int(round(sumw**2 / sumw2)) if sumw2 > 0.0 else 0


def histogram_to_root(histogram, filename: str | Path, name: str = "h") -> None:
    """Write a ``Histogram1D`` to a ROOT file as a TH1D.

    Bin contents, errors, underflow, overflow and the number of entries are
    stored. The mean and standard deviation shown by ROOT are computed from
    the bin centers, because the histogram does not keep the original values.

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
    variances = errors**2
    centers = 0.5 * (edges[:-1] + edges[1:])

    # ROOT bins: underflow, bin 1, ..., bin n, overflow
    contents = np.concatenate([
        [getattr(histogram, "underflow", 0.0)], counts,
        [getattr(histogram, "overflow", 0.0)],
    ])
    sumw2 = np.concatenate([
        [getattr(histogram, "underflow_sumw2", 0.0)], variances,
        [getattr(histogram, "overflow_sumw2", 0.0)],
    ])
    root_histogram = uproot.writing.identify.to_TH1x(
        fName=name, fTitle="", data=contents,
        fEntries=float(getattr(histogram, "total_entries", counts.sum())),
        fTsumw=float(counts.sum()), fTsumw2=float(variances.sum()),
        fTsumwx=float(np.sum(counts * centers)),
        fTsumwx2=float(np.sum(counts * centers**2)),
        fSumw2=sumw2, fXaxis=_root_axis(uproot, edges, "xaxis"),
    )
    with uproot.recreate(filename) as f:
        f[name] = root_histogram


def histogram_from_root(filename: str | Path, name: str = "h"):
    """Read a TH1 from a ROOT file as a ``Histogram1D``.

    Contents, errors, underflow and overflow are preserved. ROOT stores only
    the total number of entries, so with weighted events its split between
    regular and flow bins is an estimate.
    """
    from .histogram import Histogram1D
    uproot = _import_uproot()

    with uproot.open(filename) as f:
        h = f[name]
        contents = np.asarray(h.values(flow=True), dtype=float)
        variances = np.asarray(h.variances(flow=True), dtype=float)
        edges = np.asarray(h.axis().edges(), dtype=float)
        total = int(round(h.member("fEntries")))

    result = Histogram1D(counts=contents[1:-1], edges=edges, sumw2=variances[1:-1])
    result._underflow, result._overflow = float(contents[0]), float(contents[-1])
    result._underflow_sumw2 = float(variances[0])
    result._overflow_sumw2 = float(variances[-1])
    under = min(_effective_entries(contents[0], variances[0]), total)
    over = min(_effective_entries(contents[-1], variances[-1]), total - under)
    result._underflow_entries, result._overflow_entries = under, over
    result._entries = total - under - over
    return result


def histogram2d_to_root(histogram, filename: str | Path, name: str = "h2") -> None:
    """Write a ``Histogram2D`` to a ROOT file as a TH2D.

    Bin contents, errors and the number of entries are stored. The ROOT flow
    bins are empty, because ``Histogram2D`` does not record them.
    """
    uproot = _import_uproot()
    _require_attr(histogram, ("counts", "xedges", "yedges"), "Histogram2D")

    counts = np.asarray(histogram.counts, dtype=float)
    xedges = np.asarray(histogram.xedges, dtype=float)
    yedges = np.asarray(histogram.yedges, dtype=float)
    errors = np.asarray(
        getattr(histogram, "errors", np.sqrt(np.abs(counts))), dtype=float
    )
    variances = errors**2
    x = 0.5 * (xedges[:-1] + xedges[1:])[:, None]
    y = 0.5 * (yedges[:-1] + yedges[1:])[None, :]

    # Add the flow bins; in ROOT the x index runs fastest.
    root_histogram = uproot.writing.identify.to_TH2x(
        fName=name, fTitle="", data=np.pad(counts, 1).T.ravel(),
        fEntries=float(getattr(histogram, "entries", counts.sum())),
        fTsumw=float(counts.sum()), fTsumw2=float(variances.sum()),
        fTsumwx=float(np.sum(counts * x)), fTsumwx2=float(np.sum(counts * x**2)),
        fTsumwy=float(np.sum(counts * y)), fTsumwy2=float(np.sum(counts * y**2)),
        fTsumwxy=float(np.sum(counts * x * y)),
        fSumw2=np.pad(variances, 1).T.ravel(),
        fXaxis=_root_axis(uproot, xedges, "xaxis"),
        fYaxis=_root_axis(uproot, yedges, "yaxis"),
    )
    with uproot.recreate(filename) as f:
        f[name] = root_histogram


def histogram2d_from_root(filename: str | Path, name: str = "h2"):
    """Read a TH2 from a ROOT file as a ``Histogram2D``.

    Contents and errors are preserved. ``Histogram2D`` has no flow bins, so
    those of the TH2 are dropped; the number of entries is then exact for
    unweighted histograms and estimated for weighted ones.
    """
    from .histogram2d import Histogram2D
    uproot = _import_uproot()

    with uproot.open(filename) as f:
        h = f[name]
        contents = np.asarray(h.values(flow=True), dtype=float)
        variances = np.asarray(h.variances(flow=True), dtype=float)
        xedges = np.asarray(h.axis("x").edges(), dtype=float)
        yedges = np.asarray(h.axis("y").edges(), dtype=float)
        total = int(round(h.member("fEntries")))

    inner = (slice(1, -1), slice(1, -1))
    flow_w = contents.copy()
    flow_w2 = variances.copy()
    flow_w[inner] = flow_w2[inner] = 0.0
    entries = max(0, total - _effective_entries(flow_w.sum(), flow_w2.sum()))
    return Histogram2D(
        counts=contents[inner], xedges=xedges, yedges=yedges,
        sumw2=variances[inner], entries=entries,
    )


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
