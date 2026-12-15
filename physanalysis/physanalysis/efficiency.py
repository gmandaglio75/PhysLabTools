"""TEfficiency equivalent for physanalysis.

Provides ``Efficiency``: a binned efficiency object that wraps a passed
histogram and a total histogram, computes the efficiency per bin, and
returns confidence intervals using the same methods available in
``physanalysis.statistics.binomial_interval``.

Typical usage::

    from physanalysis import Efficiency

    eff = Efficiency(h_passed, h_total, method="wilson")
    print(eff.values)       # efficiency per bin
    print(eff.lower)        # lower CI edge
    print(eff.upper)        # upper CI edge
    print(eff.errors_lo)    # asymmetric lower error
    print(eff.errors_hi)    # asymmetric upper error

The object also exposes ``centers``, ``edges`` and ``widths`` so it can
be passed directly to ``physcanvas.EffPlot`` (new in physcanvas 0.2.0).
"""
from __future__ import annotations

import numpy as np

from .statistics import binomial_interval


class Efficiency:
    """Binned efficiency with asymmetric binomial confidence intervals.

    Parameters
    ----------
    passed : Histogram1D or array-like
        Counts (or histogram) of events passing the selection.
    total : Histogram1D or array-like
        Counts (or histogram) of all events (denominator).
        When both arguments are ``Histogram1D`` objects they must share the
        same bin edges.
    confidence_level : float, default 0.682689492
        Coverage probability (1 sigma by default).
    method : {'wilson', 'clopper-pearson', 'jeffreys'}
        Interval method forwarded to :func:`physanalysis.statistics.binomial_interval`.

    Attributes
    ----------
    values : numpy.ndarray
        Efficiency in each bin (NaN where total == 0).
    lower, upper : numpy.ndarray
        Absolute lower and upper confidence interval edges.
    errors_lo, errors_hi : numpy.ndarray
        Asymmetric errors (efficiency – lower, upper – efficiency).
    edges : numpy.ndarray or None
        Bin edges (available when input histograms are provided).
    centers, widths : numpy.ndarray or None
        Bin centers and widths.
    """

    def __init__(
        self,
        passed,
        total,
        *,
        confidence_level: float = 0.682689492,
        method: str = "wilson",
    ):
        # Accept Histogram1D objects or plain arrays
        passed_counts, total_counts, edges = self._extract(passed, total)

        if np.any(passed_counts < 0) or np.any(total_counts < 0):
            raise ValueError("Counts cannot be negative.")
        if np.any(passed_counts > total_counts):
            raise ValueError("passed counts cannot exceed total counts in any bin.")
        if not 0.0 < confidence_level < 1.0:
            raise ValueError("confidence_level must lie strictly between 0 and 1.")

        self._passed = passed_counts
        self._total = total_counts
        self.edges = edges
        self.confidence_level = confidence_level
        self.method = method

        # Compute efficiency: NaN where total == 0
        with np.errstate(invalid="ignore"):
            self.values = np.where(
                total_counts > 0,
                passed_counts / total_counts,
                np.nan,
            )

        lower, upper = binomial_interval(
            passed_counts, total_counts,
            confidence_level=confidence_level,
            method=method,
        )
        # Where total == 0, intervals are undefined
        lower = np.where(total_counts > 0, lower, np.nan)
        upper = np.where(total_counts > 0, upper, np.nan)

        self.lower = lower
        self.upper = upper
        self.errors_lo = self.values - lower
        self.errors_hi = upper - self.values

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def centers(self):
        if self.edges is None:
            return None
        return (self.edges[:-1] + self.edges[1:]) / 2.0

    @property
    def widths(self):
        if self.edges is None:
            return None
        return np.diff(self.edges)

    @property
    def n_bins(self):
        return len(self.values)

    @property
    def passed(self):
        return self._passed.copy()

    @property
    def total(self):
        return self._total.copy()

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract(passed, total):
        """Return (passed_counts, total_counts, edges_or_None)."""
        # Duck-type for Histogram1D: needs .counts and .edges
        p_is_hist = hasattr(passed, "counts") and hasattr(passed, "edges")
        t_is_hist = hasattr(total, "counts") and hasattr(total, "edges")

        if p_is_hist and t_is_hist:
            if not np.array_equal(passed.edges, total.edges):
                raise ValueError(
                    "passed and total histograms must have identical bin edges."
                )
            return (
                np.asarray(passed.counts, dtype=float),
                np.asarray(total.counts, dtype=float),
                np.asarray(passed.edges, dtype=float),
            )

        if p_is_hist or t_is_hist:
            raise TypeError(
                "passed and total must both be Histogram1D objects or both be arrays."
            )

        p = np.asarray(passed, dtype=float)
        t = np.asarray(total, dtype=float)
        if p.ndim != 1 or t.ndim != 1 or p.shape != t.shape:
            raise ValueError("passed and total must be 1D arrays of the same length.")
        return p, t, None

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __len__(self):
        return self.n_bins

    def __repr__(self):
        mean_eff = float(np.nanmean(self.values))
        return (
            f"Efficiency(n_bins={self.n_bins}, "
            f"method='{self.method}', "
            f"CL={self.confidence_level:.3f}, "
            f"mean_eff={mean_eff:.4f})"
        )


__all__ = ["Efficiency"]
