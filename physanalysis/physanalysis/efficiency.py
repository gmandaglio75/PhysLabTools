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

import warnings

import numpy as np

from .function import _integrate_bins
from .histogram_fit import _as_function, _check_p0, _FunctionFit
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
    # Fit, as TEfficiency::Fit in ROOT
    # ------------------------------------------------------------------

    def Fit(self, function, xmin=None, xmax=None, *, p0=None):
        """Fit a function to the efficiency with the binomial likelihood.

        Each bin counts as ``passed`` successes out of ``total`` trials, as
        in ``TEfficiency::Fit`` of ROOT: bins with no or all events passing
        are used as they are, and the errors of the points are not needed.
        The function gives the efficiency and is averaged over each bin.

        Parameters
        ----------
        function : FunctionType, Function1D or callable
            For example ``sigmoid``, which estimates its starting values; with
            it the plateau is kept between 0 and 1. A callable needs ``p0``.
        xmin, xmax : float, optional
            Use only the bins with their center in this range.
        p0 : sequence, optional
            Starting values.

        Returns
        -------
        EfficiencyFit
            With ``parameters``, ``errors``, ``report()`` and ``function``.
        """
        return EfficiencyFit(self, function, xmin=xmin, xmax=xmax, p0=p0).run()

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





class EfficiencyFit(_FunctionFit):
    """Fit of a function to an :class:`Efficiency` with the binomial likelihood.

    Made by :meth:`Efficiency.Fit`. Its ``y`` are the measured efficiencies,
    its ``chi2`` is Pearson's, with the binomial variance of the fitted
    efficiency, and its ``function`` is the fitted curve.
    """

    def __init__(self, efficiency, function, *, xmin=None, xmax=None, p0=None):
        edges = efficiency.edges
        if edges is None:
            raise ValueError("The fit needs the bins: make the Efficiency from two "
                             "histograms.")
        centers = 0.5 * (edges[:-1] + edges[1:])
        low = edges[0] if xmin is None else float(xmin)
        high = edges[-1] if xmax is None else float(xmax)
        if not high > low:
            raise ValueError("Require xmin < xmax.")
        self.function = function = _as_function(function, low, high, p0)
        if function.name == "sigmoid" and "Plateau" not in function.fixed:
            lower, upper = function.bounds
            index = function.parameter_names.index("Plateau")
            function.SetParLimits("Plateau", max(lower[index], 0.0), min(upper[index], 1.0))

        passed, total = efficiency.passed, efficiency.total
        used = (centers >= low) & (centers <= high) & (total > 0)
        if np.sum(used) < 2:
            raise ValueError("At least two bins with events are needed in the range.")
        values = passed[used] / total[used]
        if p0 is None:
            p0 = function._starting_values(centers[used], values, np.diff(edges)[used])
        else:
            p0 = _check_p0(function, p0)

        self.efficiency = efficiency
        self.range = (float(low), float(high))
        self.at_limit = []
        self._passed, self._total = passed[used], total[used]
        self._lower_edges, self._upper_edges = edges[:-1][used], edges[1:][used]
        super().__init__(
            function, centers[used], values, p0=p0, bounds=function.bounds,
            method="poisson", parameter_names=function.parameter_names,
            fixed=function.fixed,
        )

    _invalid_start = (
        "The function must give an efficiency between 0 and 1 at the starting "
        "values p0, in every bin, and not rule out what was seen: 0 where events "
        "passed, 1 where some did not."
    )

    def run(self, **kwargs):
        """Execute the fit, update ``function`` and return ``self``.

        A parameter that ends on one of its limits, such as a plateau at 1,
        is then fixed there, and the errors of the others are computed; its
        name is listed in ``at_limit``.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            super().run(**kwargs)
        if self.covariance is None:
            lower, upper = self.function.bounds
            values = self.parameters
            tolerance = 1e-6 * np.maximum(np.abs(values), 1.0)
            limit = ((np.abs(values - lower) < tolerance) | (np.abs(values - upper) < tolerance)) \
                & (lower < upper)
            if np.any(limit) and not np.all(limit | (lower == upper)):
                original = self.function
                function = original.copy()
                names = [n for n, at in zip(function.parameter_names, limit) if at]
                for name in names:
                    function.FixParameter(name, values[function.parameter_names.index(name)])
                refit = EfficiencyFit(self.efficiency, function, xmin=self.range[0],
                                      xmax=self.range[1], p0=values)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    refit.run(**kwargs)
                self.__dict__.update(refit.__dict__)
                self.at_limit = names
                original.SetParameters(*self.parameters)
                original.covariance = None if self.covariance is None else self.covariance.copy()
                self.function = original
                warnings.warn(
                    f"{', '.join(names)} reached the limit of the parameter and was "
                    "fixed there: it has no error, and the errors of the others are "
                    "computed with it fixed.", RuntimeWarning, stacklevel=3)
        for warning in caught:
            warnings.warn_explicit(warning.message, warning.category, warning.filename,
                                   warning.lineno)
        return self

    def _predict(self, params):
        integrals = _integrate_bins(
            lambda x: self.function(x, *params), self._lower_edges, self._upper_edges
        )
        return integrals / (self._upper_edges - self._lower_edges)

    def _statistics_model(self):
        def model(x, *params):
            # Bin averages for the data, values of the curve everywhere else
            return self._predict(params) if x is self.x else self.function(x, *params)
        return model

    def _deviance_residuals(self, params):
        """Signed square roots of the binomial deviance of each bin.

        NaN where the efficiency leaves [0, 1] or rules out what was seen.
        """
        k, n = self._passed, self._total
        p = self._predict(params)
        with np.errstate(all="ignore"):
            seen = np.where(k > 0, k * np.log(k / (n * p)), 0.0)
            missed = np.where(n > k, (n - k) * np.log((n - k) / (n * (1.0 - p))), 0.0)
            deviance = 2.0 * (seen + missed)
            valid = (p >= 0) & (p <= 1) & np.isfinite(deviance)
        return np.where(valid, np.sign(k - n * p) * np.sqrt(np.maximum(deviance, 0.0)),
                        np.nan)

    def _data_errors(self):
        p = np.clip(self._predict(self.parameters), 0.0, 1.0)
        return np.sqrt(np.maximum(p * (1.0 - p) / self._total, 1e-12))

    def _report_header(self):
        return (
            f"Fit of {self.function.name} to an efficiency from {self.range[0]:g} to "
            f"{self.range[1]:g} ({self.x.size} bins)\n"
            f"Method: binomial likelihood (min -ln L = {self.nll:.6g})"
        )


__all__ = ["Efficiency", "EfficiencyFit"]
