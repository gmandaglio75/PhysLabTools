"""One-dimensional histograms and bin-by-bin operations."""

from __future__ import annotations

import numpy as np

from .statistics import poisson_interval


class HistogramOperations:
    """Bin-by-bin operations on two one-dimensional count arrays."""

    def __init__(self, hist1, hist2):
        self.hist1 = np.asarray(hist1, dtype=float)
        self.hist2 = np.asarray(hist2, dtype=float)
        if (
            self.hist1.ndim != 1
            or self.hist2.ndim != 1
            or self.hist1.shape != self.hist2.shape
        ):
            raise ValueError("Histograms must be 1D arrays with the same shape.")
        if np.any(self.hist1 < 0) or np.any(self.hist2 < 0):
            raise ValueError("Counts cannot be negative.")

    def sum(self):
        values = self.hist1 + self.hist2
        return values, np.sqrt(values)

    def difference(self):
        return self.hist1 - self.hist2, np.sqrt(self.hist1 + self.hist2)

    def ratio(self, error="poisson"):
        values = np.full(self.hist1.shape, np.nan, dtype=float)
        errors = np.full(self.hist1.shape, np.nan, dtype=float)
        valid = self.hist2 > 0
        values[valid] = self.hist1[valid] / self.hist2[valid]

        if error == "poisson":
            errors[valid] = np.sqrt(
                self.hist1[valid] / self.hist2[valid] ** 2
                + self.hist1[valid] ** 2 / self.hist2[valid] ** 3
            )
        elif error == "binomial":
            if np.any(self.hist1 > self.hist2):
                raise ValueError("Binomial ratio requires hist1 <= hist2.")
            errors[valid] = np.sqrt(
                values[valid] * (1.0 - values[valid]) / self.hist2[valid]
            )
        else:
            raise ValueError("error must be 'poisson' or 'binomial'.")
        return values, errors


class Histogram1D:
    """One-dimensional histogram with weighted-event and flow support.

    ``counts`` stores the sum of weights in each regular bin and ``sumw2``
    stores the sum of squared weights. Underflow and overflow keep the same
    information separately. ``entries`` counts regular-bin events, while
    ``total_entries`` also includes flow entries.
    """

    def __init__(
        self,
        data=None,
        bins=10,
        range=None,
        *,
        weights=None,
        counts=None,
        edges=None,
        errors=None,
        sumw2=None,
        entries=None,
    ):
        if data is not None:
            if counts is not None or edges is not None:
                raise ValueError("Supply either data or counts and edges, not both.")
            self._init_from_data(data=data, bins=bins, range=range, weights=weights)
        elif counts is not None or edges is not None:
            self._init_from_binned_data(
                counts=counts,
                edges=edges,
                errors=errors,
                sumw2=sumw2,
                entries=entries,
                weights=weights,
            )
        else:
            if weights is not None:
                raise ValueError("weights require data or a call to fill().")
            if errors is not None or sumw2 is not None:
                raise ValueError("errors and sumw2 require counts and edges.")
            if entries is not None:
                raise ValueError("entries require counts and edges.")
            self._init_empty(bins=bins, range=range)

    @staticmethod
    def _prepare_fill_data(values, weights=None):
        values = np.asarray(values, dtype=float)
        if values.ndim == 0:
            values = values.reshape(1)
        if values.ndim != 1:
            raise ValueError("values must be a one-dimensional array.")
        if not np.all(np.isfinite(values)):
            raise ValueError("values must contain only finite values.")

        if weights is None:
            event_weights = np.ones(values.shape, dtype=float)
        else:
            event_weights = np.asarray(weights, dtype=float)
            if event_weights.ndim == 0:
                event_weights = event_weights.reshape(1)
            if event_weights.shape != values.shape:
                raise ValueError("weights must have the same shape as values.")
            if not np.all(np.isfinite(event_weights)):
                raise ValueError("weights must contain only finite values.")
        return values, event_weights

    def _reset_flow(self):
        self._underflow = 0.0
        self._overflow = 0.0
        self._underflow_sumw2 = 0.0
        self._overflow_sumw2 = 0.0
        self._underflow_entries = 0
        self._overflow_entries = 0

    def _accumulate_flow(self, values, event_weights):
        under = values < self.edges[0]
        over = values > self.edges[-1]
        self._underflow += float(np.sum(event_weights[under]))
        self._overflow += float(np.sum(event_weights[over]))
        self._underflow_sumw2 += float(np.sum(event_weights[under] ** 2))
        self._overflow_sumw2 += float(np.sum(event_weights[over] ** 2))
        self._underflow_entries += int(np.count_nonzero(under))
        self._overflow_entries += int(np.count_nonzero(over))

    def _init_from_data(self, *, data, bins, range, weights):
        data, event_weights = self._prepare_fill_data(data, weights)
        counts, edges = np.histogram(data, bins=bins, range=range, weights=event_weights)
        sumw2, check_edges = np.histogram(data, bins=edges, weights=event_weights**2)
        accepted, accepted_edges = np.histogram(data, bins=edges)
        if not np.array_equal(edges, check_edges) or not np.array_equal(edges, accepted_edges):
            raise RuntimeError("Internal histogram edge mismatch.")

        self.counts = np.asarray(counts, dtype=float)
        self.sumw2 = np.asarray(sumw2, dtype=float)
        self.edges = np.asarray(edges, dtype=float)
        self._entries = int(np.sum(accepted))
        self._reset_flow()
        self._accumulate_flow(data, event_weights)

    def _init_empty(self, *, bins, range):
        if isinstance(bins, bool):
            raise ValueError("bins must be a positive integer or a one-dimensional array of edges.")
        if isinstance(bins, (int, np.integer)):
            if bins <= 0:
                raise ValueError("bins must be a positive integer.")
            if range is None:
                raise ValueError("range must be supplied when creating an empty histogram with integer bins.")
            if not isinstance(range, (tuple, list)) or len(range) != 2:
                raise ValueError("range must contain exactly two values.")
            lower, upper = float(range[0]), float(range[1])
            if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
                raise ValueError("range must contain finite values with lower < upper.")
            edges = np.linspace(lower, upper, int(bins) + 1, dtype=float)
        else:
            if range is not None:
                raise ValueError("range cannot be supplied when bins contains explicit edges.")
            edges = np.asarray(bins, dtype=float)
            if edges.ndim != 1:
                raise ValueError("bin edges must be one-dimensional.")
            if edges.size < 2:
                raise ValueError("at least two bin edges are required.")
            if not np.all(np.isfinite(edges)):
                raise ValueError("bin edges must contain only finite values.")
            if np.any(np.diff(edges) <= 0):
                raise ValueError("bin edges must be strictly increasing.")

        self.edges = edges.copy()
        self.counts = np.zeros(self.edges.size - 1, dtype=float)
        self.sumw2 = np.zeros_like(self.counts)
        self._entries = 0
        self._reset_flow()

    def _init_from_binned_data(self, *, counts, edges, errors, sumw2, entries, weights):
        if weights is not None:
            raise ValueError("weights can only be used when data is supplied.")
        if counts is None or edges is None:
            raise ValueError("Supply data, or counts and edges.")

        counts = np.asarray(counts, dtype=float)
        edges = np.asarray(edges, dtype=float)
        if counts.ndim != 1:
            raise ValueError("counts must be a one-dimensional array.")
        if edges.ndim != 1:
            raise ValueError("edges must be a one-dimensional array.")
        if edges.size != counts.size + 1:
            raise ValueError("edges must have len(counts) + 1 values.")
        if not np.all(np.isfinite(edges)):
            raise ValueError("edges must contain only finite values.")
        if np.any(np.diff(edges) <= 0):
            raise ValueError("edges must be strictly increasing.")
        if errors is not None and sumw2 is not None:
            raise ValueError("Supply either errors or sumw2, not both.")

        if sumw2 is not None:
            variance = np.asarray(sumw2, dtype=float)
        elif errors is not None:
            errors = np.asarray(errors, dtype=float)
            if errors.shape != counts.shape:
                raise ValueError("errors shape mismatch.")
            if np.any(errors < 0):
                raise ValueError("errors must contain finite non-negative values.")
            variance = errors**2
        else:
            if np.any(counts < 0):
                raise ValueError("Negative counts require explicit errors or sumw2.")
            variance = counts.copy()

        if variance.shape != counts.shape:
            raise ValueError("sumw2 shape mismatch.")
        finite_variance = variance[np.isfinite(variance)]
        if np.any(finite_variance < 0):
            raise ValueError("sumw2 must contain non-negative values.")

        if entries is None:
            finite_counts = counts[np.isfinite(counts)]
            self._entries = float(max(0.0, np.sum(finite_counts)))
        else:
            if isinstance(entries, bool) or not isinstance(entries, (int, np.integer)) or entries < 0:
                raise ValueError("entries must be a non-negative integer.")
            self._entries = int(entries)

        self.counts = counts.copy()
        self.edges = edges.copy()
        self.sumw2 = variance.copy()
        self._reset_flow()

    @property
    def centers(self):
        return (self.edges[:-1] + self.edges[1:]) / 2.0

    @property
    def widths(self):
        return np.diff(self.edges)

    @property
    def n_bins(self):
        return self.counts.size

    @property
    def errors(self):
        return np.sqrt(self.sumw2)

    @errors.setter
    def errors(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != self.counts.shape:
            raise ValueError("errors shape mismatch.")
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("errors must contain finite non-negative values.")
        self.sumw2 = values**2

    @property
    def entries(self):
        return self._entries

    @property
    def total_entries(self):
        return self._entries + self._underflow_entries + self._overflow_entries

    @property
    def sumw(self):
        return float(np.sum(self.counts))

    @property
    def sumw2_total(self):
        return float(np.sum(self.sumw2))

    @property
    def underflow(self):
        return self._underflow

    @property
    def overflow(self):
        return self._overflow

    @property
    def underflow_sumw2(self):
        return self._underflow_sumw2

    @property
    def overflow_sumw2(self):
        return self._overflow_sumw2

    @property
    def underflow_entries(self):
        return self._underflow_entries

    @property
    def overflow_entries(self):
        return self._overflow_entries

    @property
    def underflow_error(self):
        return float(np.sqrt(self._underflow_sumw2))

    @property
    def overflow_error(self):
        return float(np.sqrt(self._overflow_sumw2))

    @property
    def mean(self):
        return np.nan if self.sumw == 0 else float(np.average(self.centers, weights=self.counts))

    @property
    def std(self):
        if self.sumw == 0:
            return np.nan
        return float(np.sqrt(np.average((self.centers - self.mean) ** 2, weights=self.counts)))

    def fill(self, values, weights=None):
        values, event_weights = self._prepare_fill_data(values, weights)
        added_counts, edges1 = np.histogram(values, bins=self.edges, weights=event_weights)
        added_sumw2, edges2 = np.histogram(values, bins=self.edges, weights=event_weights**2)
        accepted, edges3 = np.histogram(values, bins=self.edges)
        if not all(np.array_equal(e, self.edges) for e in (edges1, edges2, edges3)):
            raise RuntimeError("Internal histogram edge mismatch.")
        self.counts += np.asarray(added_counts, dtype=float)
        self.sumw2 += np.asarray(added_sumw2, dtype=float)
        self._entries += int(np.sum(accepted))
        self._accumulate_flow(values, event_weights)
        return self

    def integral(self, width=False, *, include_flow=False):
        if width and include_flow:
            raise ValueError("include_flow=True cannot be combined with width=True.")
        if width:
            return float(np.sum(self.counts * self.widths))
        value = self.sumw
        if include_flow:
            value += self._underflow + self._overflow
        return float(value)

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
        target._underflow *= factor
        target._overflow *= factor
        target._underflow_sumw2 *= factor**2
        target._overflow_sumw2 *= factor**2
        return target

    def normalize(self, inplace=False):
        norm = self.sumw
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Cannot normalize an empty or non-positive histogram.")
        target = self if inplace else self.copy()
        target.counts /= norm
        target.sumw2 /= norm**2
        return target

    def density(self, inplace=False):
        norm = self.sumw
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Cannot convert an empty or non-positive histogram to a density.")
        target = self if inplace else self.copy()
        scale = norm * self.widths
        target.counts /= scale
        target.sumw2 /= scale**2
        return target

    def rebin(self, factor, *, inplace=False):
        if isinstance(factor, bool) or not isinstance(factor, (int, np.integer)):
            raise ValueError("factor must be a positive integer.")
        factor = int(factor)
        if factor <= 0:
            raise ValueError("factor must be a positive integer.")
        if self.n_bins % factor != 0:
            raise ValueError(
                f"Number of bins ({self.n_bins}) must be divisible by rebin factor ({factor})."
            )
        if factor == 1:
            return self if inplace else self.copy()

        n_new = self.n_bins // factor
        new_counts = self.counts.reshape(n_new, factor).sum(axis=1)
        new_sumw2 = self.sumw2.reshape(n_new, factor).sum(axis=1)
        new_edges = np.concatenate((self.edges[:-1:factor], self.edges[-1:]))

        if inplace:
            self.counts = new_counts
            self.sumw2 = new_sumw2
            self.edges = new_edges
            return self

        rebinned = Histogram1D(counts=new_counts, edges=new_edges, sumw2=new_sumw2)
        rebinned._copy_bookkeeping_from(self)
        return rebinned

    def _copy_bookkeeping_from(self, other):
        self._entries = other._entries
        self._underflow = other._underflow
        self._overflow = other._overflow
        self._underflow_sumw2 = other._underflow_sumw2
        self._overflow_sumw2 = other._overflow_sumw2
        self._underflow_entries = other._underflow_entries
        self._overflow_entries = other._overflow_entries

    def copy(self):
        copied = Histogram1D(
            counts=self.counts.copy(),
            edges=self.edges.copy(),
            sumw2=self.sumw2.copy(),
        )
        copied._copy_bookkeeping_from(self)
        return copied

    def poisson_interval(self, confidence_level=0.682689492):
        return poisson_interval(self.counts, confidence_level)

    def _compatible(self, other):
        if not isinstance(other, Histogram1D):
            raise ValueError("other must be a Histogram1D.")
        if self.edges.shape != other.edges.shape or not np.allclose(self.edges, other.edges):
            raise ValueError("Histograms need identical bin edges.")

    def __add__(self, other):
        self._compatible(other)
        result = Histogram1D(
            counts=self.counts + other.counts,
            edges=self.edges,
            sumw2=self.sumw2 + other.sumw2,
            entries=self._integer_entries() + other._integer_entries(),
        )
        result._underflow = self._underflow + other._underflow
        result._overflow = self._overflow + other._overflow
        result._underflow_sumw2 = self._underflow_sumw2 + other._underflow_sumw2
        result._overflow_sumw2 = self._overflow_sumw2 + other._overflow_sumw2
        result._underflow_entries = self._underflow_entries + other._underflow_entries
        result._overflow_entries = self._overflow_entries + other._overflow_entries
        return result

    def __sub__(self, other):
        self._compatible(other)
        result = Histogram1D(
            counts=self.counts - other.counts,
            edges=self.edges,
            sumw2=self.sumw2 + other.sumw2,
            entries=self._integer_entries() + other._integer_entries(),
        )
        result._underflow = self._underflow - other._underflow
        result._overflow = self._overflow - other._overflow
        result._underflow_sumw2 = self._underflow_sumw2 + other._underflow_sumw2
        result._overflow_sumw2 = self._overflow_sumw2 + other._overflow_sumw2
        result._underflow_entries = self._underflow_entries + other._underflow_entries
        result._overflow_entries = self._overflow_entries + other._overflow_entries
        return result

    def ratio(self, other, error="poisson"):
        self._compatible(other)
        values, errors = HistogramOperations(self.counts, other.counts).ratio(error)
        return Histogram1D(counts=values, edges=self.edges, errors=errors, entries=0)

    def __truediv__(self, other):
        return self.ratio(other)

    def _integer_entries(self):
        if isinstance(self._entries, (int, np.integer)):
            return int(self._entries)
        if not np.isfinite(self._entries):
            return 0
        return max(0, int(round(self._entries)))

    # --- Methods named after ROOT's TH1 -----------------------------------

    def Fit(self, function, xmin=None, xmax=None, *, p0=None, method="auto"):
        """Fit a function to the histogram and return the result.

        The function gives the expected content of a bin, so that it can be
        drawn over the histogram; it is averaged over each bin (option ``"I"``
        of ROOT).

        Parameters
        ----------
        function : FunctionType, Function1D or callable
            For example ``gaus``, or ``gaus + pol1``. A :class:`Function1D` is
            updated with the fitted parameters; its limits and fixed
            parameters are respected. A callable ``f(x, *parameters)`` needs
            ``p0``.
        xmin, xmax : float, optional
            Use only the bins with their center in this range.
        p0 : sequence, optional
            Starting values. Ready-made functions can estimate them.
        method : {'auto', 'poisson', 'chi2'}
            ``'auto'`` uses the Poisson likelihood for unweighted histograms
            and the chi-square for weighted ones. **ROOT always uses the
            chi-square by default**, without the empty bins, as
            ``method='chi2'`` does here.

        Returns
        -------
        HistogramFit
            With ``parameters``, ``errors``, ``chi2``, ``report()`` and the
            fitted ``function``.
        """
        from .histogram_fit import HistogramFit

        fit = HistogramFit(self, function, xmin=xmin, xmax=xmax, p0=p0, method=method).run()
        drawn = fit.function.copy()
        drawn.xmin, drawn.xmax = fit.range
        self._fitted = (drawn, self.counts.copy(), self.edges.copy())
        return fit

    def Draw(self, option="", *, ax=None, color=None, label=None, fit=True):
        """Draw the histogram and return the Matplotlib axes.

        Options can be combined: ``"HIST"`` outline (default), ``"F"`` filled,
        ``"E"`` points with errors, ``"same"`` to add to the current plot. The
        function of the last :meth:`Fit` is also drawn, unless ``fit=False``
        or the histogram has changed. Requires ``physcanvas``.

        As in ROOT, it is drawn on the active ``physcanvas.Canvas``, replacing
        its content unless ``"same"`` is given. Without one, or without
        ``"same"`` on a Matplotlib figure, a new figure is opened. In a
        terminal, call ``physcanvas.set_interactive(True)`` to see it at once.
        """
        from ._draw import draw_histogram

        function = None
        if fit and getattr(self, "_fitted", None) is not None:
            fitted, counts, edges = self._fitted
            if np.array_equal(counts, self.counts) and np.array_equal(edges, self.edges):
                function = fitted
        return draw_histogram(self, option, ax, color, label, function)

    def Interpolate(self, x):
        """Linear interpolation between bin centers, constant beyond them."""
        values = np.interp(x, self.centers, self.counts)
        return float(values) if np.ndim(values) == 0 else values

    def Integral(self, xmin=None, xmax=None, *, width=False):
        """Content between ``xmin`` and ``xmax``, without flow bins.

        Unlike in ROOT, the limits are values of x, not bin numbers. A bin cut
        by a limit contributes in proportion. ``width=True`` multiplies each
        content by the bin width.
        """
        low = self.edges[0] if xmin is None else float(xmin)
        high = self.edges[-1] if xmax is None else float(xmax)
        if not high >= low:
            raise ValueError("Require xmin <= xmax.")
        overlap = np.minimum(self.edges[1:], high) - np.maximum(self.edges[:-1], low)
        overlap = np.clip(overlap, 0.0, None)
        return float(np.sum(self.counts * (overlap if width else overlap / self.widths)))

    def GetCumulative(self, forward=True, *, normalize=False):
        """Histogram of the running sum, from the left or (``forward=False``) the right.

        Flow bins are not included. With ``normalize=True`` the sum reaches 1.
        The errors of different bins are correlated.
        """
        step = 1 if forward else -1
        counts = np.cumsum(self.counts[::step])[::step]
        sumw2 = np.cumsum(self.sumw2[::step])[::step]
        if normalize:
            if not self.sumw > 0:
                raise ValueError("Cannot normalize an empty or non-positive histogram.")
            counts, sumw2 = counts / self.sumw, sumw2 / self.sumw**2
        return Histogram1D(
            counts=counts, edges=self.edges, sumw2=sumw2, entries=self._integer_entries()
        )

    def GetRandom(self, size=None, *, rng=None):
        """Random numbers distributed like the histogram, uniform within bins.

        Returns one float, or an array when ``size`` is given. ``rng`` is a
        seed or a ``numpy.random.Generator``; pass a generator to obtain new
        numbers at each call.
        """
        if not np.all(self.counts >= 0) or not self.sumw > 0:
            raise ValueError("GetRandom requires non-negative counts and a positive sum.")
        rng = np.random.default_rng(rng)
        bins = rng.choice(self.n_bins, size=size, p=self.counts / self.sumw)
        values = self.edges[bins] + self.widths[bins] * rng.random(size)
        return float(values) if size is None else values

    def FillRandom(self, source, n, *, rng=None):
        """Fill with ``n`` random numbers distributed like a function or a histogram.

        As in ROOT, a function is sampled only within the range of this
        histogram, so nothing ends in the flow bins; numbers from another
        histogram can. ``rng`` is a seed or a ``numpy.random.Generator``.
        Returns the histogram itself.

        Parameters
        ----------
        source : Function1D or Histogram1D
            For example ``gaus(0, 10, [1, 5, 0.5])``.
        n : int
            How many numbers.
        """
        if isinstance(n, (bool, np.bool_)) or not float(n).is_integer() or n < 1:
            raise ValueError("n must be a positive integer.")
        n = int(n)
        if isinstance(source, Histogram1D):
            return self.fill(source.GetRandom(n, rng=rng))
        if not hasattr(source, "GetRandom") or not hasattr(source, "xmin"):
            raise TypeError(
                "source must be a Function1D, such as gaus(0, 10, [1, 5, 0.5]), "
                "or a Histogram1D."
            )
        low = max(float(source.xmin), float(self.edges[0]))
        high = min(float(source.xmax), float(self.edges[-1]))
        if not high > low:
            raise ValueError("The range of the function does not overlap the histogram.")
        return self.fill(source.GetRandom(n, xmin=low, xmax=high, rng=rng))

    def __repr__(self):
        return (
            "Histogram1D("
            f"n_bins={self.n_bins}, entries={self.entries}, "
            f"sumw={self.sumw}, underflow={self.underflow}, "
            f"overflow={self.overflow})"
        )


__all__ = ["HistogramOperations", "Histogram1D"]


# --- Monkey-patched new methods injected at module level ---

def _h1d_slice(self, xlo, xhi):
    """Return a new Histogram1D restricted to [xlo, xhi] (bin centers)."""
    xlo, xhi = float(xlo), float(xhi)
    if xhi <= xlo:
        raise ValueError("xhi must be greater than xlo.")
    mask = (self.centers >= xlo) & (self.centers <= xhi)
    if not np.any(mask):
        raise ValueError("No bins fall within the requested range.")
    indices = np.where(mask)[0]
    new_edges = self.edges[indices[0]: indices[-1] + 2]
    return Histogram1D(counts=self.counts[mask], edges=new_edges, sumw2=self.sumw2[mask])

def _h1d_save(self, path, *, compressed=True):
    """Save to NPZ. See physanalysis.io.save_histogram."""
    from .io import save_histogram
    save_histogram(self, path, compressed=compressed)

@classmethod
def _h1d_load(cls, path):
    """Load from NPZ. See physanalysis.io.load_histogram."""
    from .io import load_histogram
    return load_histogram(path)

def _h1d_efficiency(self, total, *, confidence_level=0.682689492, method="wilson"):
    """Compute efficiency treating self as the passed histogram."""
    from .efficiency import Efficiency
    return Efficiency(self, total, confidence_level=confidence_level, method=method)

Histogram1D.slice = _h1d_slice
Histogram1D.save = _h1d_save
Histogram1D.load = _h1d_load
Histogram1D.efficiency = _h1d_efficiency


def _h1d_background(self, iterations=20, *, smoothing=None):
    """Background under the peaks, estimated with SNIP, as a new histogram.

    As ``TSpectrum::Background`` in ROOT: peaks narrower than about
    ``iterations`` bins are clipped away. ``smoothing`` is the standard
    deviation, in bins, of a Gaussian smoothing applied first, so that the
    estimate does not follow the lower edge of the fluctuations; by default
    ``iterations / 4``, the width of the widest peaks removed. Set it to 0 for
    the plain algorithm. See :func:`physanalysis.peaks.snip`.
    """
    from .peaks import _bin_width, snip
    _bin_width(self)
    if smoothing is None:
        smoothing = iterations / 4
    return Histogram1D(counts=snip(self.counts, iterations, smoothing=smoothing),
                       edges=self.edges.copy(), errors=np.zeros(self.n_bins))

def _h1d_find_peaks(self, sigma, *, threshold=4.0, iterations=None, xmin=None, xmax=None):
    """Find peaks of standard deviation about ``sigma`` (in units of x).

    A peak is accepted when it stands out from the statistical fluctuations
    of the counts by ``threshold`` standard deviations. Returns a
    :class:`physanalysis.peaks.PeakSearch`, whose ``Fit`` method fits them.
    """
    from .peaks import PeakSearch
    return PeakSearch(self, sigma, threshold=threshold, iterations=iterations,
                      xmin=xmin, xmax=xmax)

Histogram1D.background = _h1d_background
Histogram1D.find_peaks = _h1d_find_peaks
