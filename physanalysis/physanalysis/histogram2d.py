"""Two-dimensional weighted histograms."""

from __future__ import annotations

import numpy as np

from .histogram import Histogram1D


class Histogram2D:
    """Two-dimensional histogram with weights and ``sumw2`` support."""

    def __init__(self, x=None, y=None, bins=(10, 10), range=None, *,
                 weights=None, counts=None, xedges=None, yedges=None,
                 errors=None, sumw2=None, entries=None):
        has_data = x is not None or y is not None
        has_binned = counts is not None or xedges is not None or yedges is not None
        if has_data:
            if x is None or y is None:
                raise ValueError("x and y must be supplied together.")
            if has_binned:
                raise ValueError("Supply either x and y, or counts and edges, not both.")
            self._from_data(x, y, bins, range, weights)
        elif has_binned:
            self._from_binned(counts, xedges, yedges, errors, sumw2, entries, weights)
        else:
            if weights is not None:
                raise ValueError("weights require x and y or a call to fill().")
            if errors is not None or sumw2 is not None or entries is not None:
                raise ValueError("errors, sumw2 and entries require counts and edges.")
            self._empty(bins, range)

    @staticmethod
    def _prepare(x, y, weights=None):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim == 0:
            x = x.reshape(1)
        if y.ndim == 0:
            y = y.reshape(1)
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("x and y must be one-dimensional arrays.")
        if x.shape != y.shape:
            raise ValueError("x and y must have the same shape.")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("x and y must contain only finite values.")
        if weights is None:
            w = np.ones(x.shape, dtype=float)
        else:
            w = np.asarray(weights, dtype=float)
            if w.ndim == 0:
                w = w.reshape(1)
            if w.shape != x.shape:
                raise ValueError("weights must have the same shape as x and y.")
            if not np.all(np.isfinite(w)):
                raise ValueError("weights must contain only finite values.")
        return x, y, w

    @staticmethod
    def _axis_edges(spec, limits, name):
        if isinstance(spec, bool):
            raise ValueError(f"{name} bins must be a positive integer or edge array.")
        if isinstance(spec, (int, np.integer)):
            if spec <= 0:
                raise ValueError(f"{name} bins must be positive.")
            if limits is None:
                raise ValueError("range must be supplied for empty integer-bin histograms.")
            low, high = map(float, limits)
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                raise ValueError("range limits must be finite with lower < upper.")
            return np.linspace(low, high, int(spec) + 1)
        edges = np.asarray(spec, dtype=float)
        if edges.ndim != 1 or edges.size < 2:
            raise ValueError(f"{name} edges must be one-dimensional with at least two values.")
        if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
            raise ValueError(f"{name} edges must be finite and strictly increasing.")
        if limits is not None:
            raise ValueError("range cannot be supplied with explicit edges.")
        return edges

    def _empty(self, bins, limits):
        if isinstance(bins, (int, np.integer)) and not isinstance(bins, bool):
            bins = (bins, bins)
        if not isinstance(bins, (tuple, list)) or len(bins) != 2:
            raise ValueError("bins must be an integer or a pair of bin specifications.")
        if limits is None:
            xr = yr = None
        else:
            if not isinstance(limits, (tuple, list)) or len(limits) != 2:
                raise ValueError("range must contain x and y ranges.")
            xr, yr = limits
        self.xedges = self._axis_edges(bins[0], xr, "x")
        self.yedges = self._axis_edges(bins[1], yr, "y")
        self.counts = np.zeros((len(self.xedges) - 1, len(self.yedges) - 1))
        self.sumw2 = np.zeros_like(self.counts)
        self._entries = 0

    def _from_data(self, x, y, bins, limits, weights):
        x, y, w = self._prepare(x, y, weights)
        self.counts, self.xedges, self.yedges = np.histogram2d(
            x, y, bins=bins, range=limits, weights=w
        )
        self.sumw2 = np.histogram2d(
            x, y, bins=(self.xedges, self.yedges), weights=w**2
        )[0]
        self._entries = int(np.sum(np.histogram2d(
            x, y, bins=(self.xedges, self.yedges)
        )[0]))

    def _from_binned(self, counts, xedges, yedges, errors, sumw2, entries, weights):
        if weights is not None:
            raise ValueError("weights can only be used with x and y.")
        if counts is None or xedges is None or yedges is None:
            raise ValueError("counts, xedges and yedges must be supplied together.")
        counts = np.asarray(counts, dtype=float)
        xedges = np.asarray(xedges, dtype=float)
        yedges = np.asarray(yedges, dtype=float)
        if counts.ndim != 2:
            raise ValueError("counts must be two-dimensional.")
        if counts.shape != (len(xedges) - 1, len(yedges) - 1):
            raise ValueError("counts shape must match xedges and yedges.")
        for name, edges in (("xedges", xedges), ("yedges", yedges)):
            if edges.ndim != 1 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
                raise ValueError(f"{name} must be finite and strictly increasing.")
        if errors is not None and sumw2 is not None:
            raise ValueError("Supply either errors or sumw2, not both.")
        if sumw2 is not None:
            variance = np.asarray(sumw2, dtype=float)
        elif errors is not None:
            errors = np.asarray(errors, dtype=float)
            if errors.shape != counts.shape or np.any(errors < 0):
                raise ValueError("errors shape mismatch or negative errors.")
            variance = errors**2
        else:
            if np.any(counts < 0):
                raise ValueError("Negative counts require explicit errors or sumw2.")
            variance = counts.copy()
        if variance.shape != counts.shape or not np.all(np.isfinite(variance)) or np.any(variance < 0):
            raise ValueError("sumw2 shape mismatch or invalid values.")
        if entries is not None and (
            isinstance(entries, bool) or not isinstance(entries, (int, np.integer)) or entries < 0
        ):
            raise ValueError("entries must be a non-negative integer.")
        self.counts = counts.copy()
        self.sumw2 = variance.copy()
        self.xedges = xedges.copy()
        self.yedges = yedges.copy()
        self._entries = float(np.sum(counts)) if entries is None else int(entries)

    @property
    def errors(self):
        return np.sqrt(self.sumw2)

    @property
    def entries(self):
        return self._entries

    @property
    def sumw(self):
        return float(np.sum(self.counts))

    @property
    def sumw2_total(self):
        return float(np.sum(self.sumw2))

    @property
    def shape(self):
        return self.counts.shape

    @property
    def xcenters(self):
        return (self.xedges[:-1] + self.xedges[1:]) / 2

    @property
    def ycenters(self):
        return (self.yedges[:-1] + self.yedges[1:]) / 2

    @property
    def xwidths(self):
        return np.diff(self.xedges)

    @property
    def ywidths(self):
        return np.diff(self.yedges)

    @property
    def bin_areas(self):
        return self.xwidths[:, None] * self.ywidths[None, :]

    def fill(self, x, y, weights=None):
        x, y, w = self._prepare(x, y, weights)
        self.counts += np.histogram2d(x, y, bins=(self.xedges, self.yedges), weights=w)[0]
        self.sumw2 += np.histogram2d(x, y, bins=(self.xedges, self.yedges), weights=w**2)[0]
        self._entries += int(np.sum(np.histogram2d(x, y, bins=(self.xedges, self.yedges))[0]))
        return self

    def integral(self, area=False):
        return float(np.sum(self.counts * self.bin_areas)) if area else self.sumw

    def scale(self, factor, *, inplace=False):
        if isinstance(factor, bool):
            raise ValueError("factor must be a finite number.")
        try:
            factor = float(factor)
        except (TypeError, ValueError) as exc:
            raise ValueError("factor must be a finite number.") from exc
        if not np.isfinite(factor):
            raise ValueError("factor must be a finite number.")
        target = self if inplace else self.copy()
        target.counts *= factor
        target.sumw2 *= factor**2
        return target

    def normalize(self, inplace=False):
        if not np.isfinite(self.sumw) or self.sumw <= 0:
            raise ValueError("Cannot normalize an empty or non-positive histogram.")
        target = self if inplace else self.copy()
        norm = self.sumw
        target.counts /= norm
        target.sumw2 /= norm**2
        return target

    def density(self, inplace=False):
        if not np.isfinite(self.sumw) or self.sumw <= 0:
            raise ValueError("Cannot convert an empty or non-positive histogram to a density.")
        target = self if inplace else self.copy()
        scale = self.sumw * self.bin_areas
        target.counts /= scale
        target.sumw2 /= scale**2
        return target

    def copy(self):
        result = Histogram2D(
            counts=self.counts, xedges=self.xedges, yedges=self.yedges,
            sumw2=self.sumw2
        )
        result._entries = self._entries
        return result

    def project_x(self):
        result = Histogram1D(
            counts=self.counts.sum(axis=1), edges=self.xedges,
            sumw2=self.sumw2.sum(axis=1)
        )
        result._entries = self._entries
        return result

    def project_y(self):
        result = Histogram1D(
            counts=self.counts.sum(axis=0), edges=self.yedges,
            sumw2=self.sumw2.sum(axis=0)
        )
        result._entries = self._entries
        return result

    def _compatible(self, other):
        if not isinstance(other, Histogram2D):
            raise ValueError("other must be a Histogram2D.")
        if not np.array_equal(self.xedges, other.xedges) or not np.array_equal(self.yedges, other.yedges):
            raise ValueError("Histograms need identical x and y bin edges.")

    def __add__(self, other):
        self._compatible(other)
        return Histogram2D(
            counts=self.counts + other.counts, xedges=self.xedges,
            yedges=self.yedges, sumw2=self.sumw2 + other.sumw2,
            entries=int(round(self._entries + other._entries))
        )

    def __sub__(self, other):
        self._compatible(other)
        return Histogram2D(
            counts=self.counts - other.counts, xedges=self.xedges,
            yedges=self.yedges, sumw2=self.sumw2 + other.sumw2,
            entries=int(round(self._entries + other._entries))
        )

    def __repr__(self):
        return f"Histogram2D(shape={self.shape}, entries={self.entries}, sumw={self.sumw})"


__all__ = ["Histogram2D"]


# --- Monkey-patched new methods injected at module level ---

def _h2d_slice_x(self, xlo, xhi):
    """Project onto y after selecting bins with x-center in [xlo, xhi].

    Returns a ``Histogram1D`` summed over the selected x range.
    """
    xlo, xhi = float(xlo), float(xhi)
    xcenters = (self.xedges[:-1] + self.xedges[1:]) / 2.0
    mask = (xcenters >= xlo) & (xcenters <= xhi)
    if not np.any(mask):
        raise ValueError("No x bins fall within the requested range.")
    return Histogram1D(
        counts=self.counts[mask, :].sum(axis=0),
        edges=self.yedges,
        sumw2=self.sumw2[mask, :].sum(axis=0),
    )

def _h2d_slice_y(self, ylo, yhi):
    """Project onto x after selecting bins with y-center in [ylo, yhi].

    Returns a ``Histogram1D`` summed over the selected y range.
    """
    ylo, yhi = float(ylo), float(yhi)
    ycenters = (self.yedges[:-1] + self.yedges[1:]) / 2.0
    mask = (ycenters >= ylo) & (ycenters <= yhi)
    if not np.any(mask):
        raise ValueError("No y bins fall within the requested range.")
    return Histogram1D(
        counts=self.counts[:, mask].sum(axis=1),
        edges=self.xedges,
        sumw2=self.sumw2[:, mask].sum(axis=1),
    )

def _h2d_save(self, path, *, compressed=True):
    """Save to NPZ. See physanalysis.io.save_histogram2d."""
    from .io import save_histogram2d
    save_histogram2d(self, path, compressed=compressed)

@classmethod
def _h2d_load(cls, path):
    """Load from NPZ. See physanalysis.io.load_histogram2d."""
    from .io import load_histogram2d
    return load_histogram2d(path)

def _h2d_rebin(self, x_factor=1, y_factor=1):
    """Rebin by integer factors along each axis.

    Parameters
    ----------
    x_factor, y_factor : int
        Rebin factors. The number of bins along each axis must be divisible.

    Returns
    -------
    Histogram2D
    """
    nx, ny = self.counts.shape
    for factor, n, name in ((x_factor, nx, "x"), (y_factor, ny, "y")):
        factor = int(factor)
        if factor <= 0:
            raise ValueError(f"{name}_factor must be positive.")
        if n % factor != 0:
            raise ValueError(f"Number of {name} bins ({n}) must be divisible by {name}_factor ({factor}).")
    xf, yf = int(x_factor), int(y_factor)
    nx_new, ny_new = nx // xf, ny // yf
    new_counts = self.counts.reshape(nx_new, xf, ny_new, yf).sum(axis=(1, 3))
    new_sumw2 = self.sumw2.reshape(nx_new, xf, ny_new, yf).sum(axis=(1, 3))
    new_xedges = np.concatenate((self.xedges[:-1:xf], self.xedges[-1:]))
    new_yedges = np.concatenate((self.yedges[:-1:yf], self.yedges[-1:]))
    return Histogram2D(counts=new_counts, xedges=new_xedges, yedges=new_yedges, sumw2=new_sumw2)

Histogram2D.slice_x = _h2d_slice_x
Histogram2D.slice_y = _h2d_slice_y
Histogram2D.save = _h2d_save
Histogram2D.load = _h2d_load
Histogram2D.rebin = _h2d_rebin
