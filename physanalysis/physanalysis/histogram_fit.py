"""Fits of histograms, used by :meth:`Histogram1D.Fit`."""
from __future__ import annotations

import numpy as np

from .fit import Fit
from .function import Function1D, FunctionType, _integrate_bins


def _as_function(function, low, high, p0):
    """The function of a fit: created on the interval if needed."""
    if isinstance(function, FunctionType):
        return function(low, high)
    if isinstance(function, Function1D):
        return function
    return Function1D(function, low, high, p0)


def _check_p0(function, p0):
    """Starting values given by the user, with the fixed parameters applied."""
    p0 = np.array(p0, dtype=float)
    if p0.shape != (function.n_parameters,):
        raise ValueError(
            f"p0 must contain {function.n_parameters} values: "
            f"{function.parameter_names}."
        )
    p0 = np.where(function._fixed, function._lower, p0)
    for name, value, lo, hi in zip(function.parameter_names, p0, *function.bounds):
        if not lo <= value <= hi:
            raise ValueError(
                f"The starting value of {name} ({value:g}) is outside its "
                f"limits [{lo:g}, {hi:g}]."
            )
    return p0


class _FunctionFit(Fit):
    """A fit that updates its ``function`` with the result."""

    def run(self, **kwargs):
        """Execute the fit, update ``function`` and return ``self``."""
        super().run(**kwargs)
        self.function.SetParameters(*self.parameters)
        if self.covariance is not None:
            self.function.covariance = self.covariance.copy()
        return self


class HistogramFit(_FunctionFit):
    """Fit of a function to the bins of a histogram.

    It is a :class:`Fit` whose prediction for each bin is the average of the
    function over the bin, so that wide bins do not bias the result. The
    fitted function is available as ``function``.
    """

    def __init__(self, histogram, function, *, xmin=None, xmax=None, p0=None, method="auto"):
        lower, upper = histogram.edges[:-1], histogram.edges[1:]
        centers, counts = histogram.centers, histogram.counts
        low = histogram.edges[0] if xmin is None else float(xmin)
        high = histogram.edges[-1] if xmax is None else float(xmax)
        if not high > low:
            raise ValueError("Require xmin < xmax.")

        self.function = function = _as_function(function, low, high, p0)

        used = (centers >= low) & (centers <= high)
        if not np.any(used):
            raise ValueError("No bins have their center in the requested range.")

        if method == "auto":
            # Unweighted counts have a variance equal to their value.
            unweighted = np.all(counts >= 0) and np.allclose(histogram.sumw2, counts)
            method = "poisson" if unweighted else "chi2"
        if method not in {"poisson", "chi2"}:
            raise ValueError("method must be 'auto', 'poisson' or 'chi2'.")

        if p0 is None:
            p0 = function._starting_values(
                centers[used], counts[used], (upper - lower)[used]
            )
        else:
            p0 = _check_p0(function, p0)

        errors = None
        self.n_excluded = 0
        if method == "chi2":
            errors = histogram.errors
            self.n_excluded = int(np.sum(used & ~(errors > 0)))
            used &= errors > 0
            errors = errors[used]
        self.histogram = histogram
        self.range = (float(low), float(high))
        self._lower_edges, self._upper_edges = lower[used], upper[used]
        super().__init__(
            function, centers[used], counts[used], yerr=errors, p0=p0,
            bounds=function.bounds, method=method,
            parameter_names=function.parameter_names, fixed=function.fixed,
        )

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

    def _report_header(self):
        bins = f"{self.x.size} bins"
        if self.n_excluded:
            bins += f", {self.n_excluded} without error excluded"
        method = "chi-square"
        if self.method == "poisson":
            method = f"Poisson likelihood (min -ln L = {self.nll:.6g})"
        return (
            f"Fit of {self.function.name} from {self.range[0]:g} to "
            f"{self.range[1]:g} ({bins})\nMethod: {method}"
        )


__all__ = ["HistogramFit"]
