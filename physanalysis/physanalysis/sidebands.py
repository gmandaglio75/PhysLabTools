"""Background under a narrow signal, estimated from the sidebands.

The bins around the signal are excluded, a Chebyshev polynomial is fitted to
those on both sides and interpolated under the signal, with its error. The
method is the one used by KLOE in the search for the U boson, Phys. Lett. B
736, 459 (2014). The polynomial is linear in its parameters, so that the
errors come from exact derivatives.
"""
from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
from scipy.special import xlogy
from scipy.stats import chi2 as chi2_distribution
from scipy.stats import norm

from .function import _integrate_bins
from .histogram import Histogram1D


# p-value below which a higher degree is preferred. In simulated spectra a
# stricter choice, such as 0.05, often ignores a real curvature and gives errors
# that are too small.
_LEVEL = 0.32
_POOR = 0.01  # p-value of a poor fit


class _PoorFitWarning(RuntimeWarning):
    pass


def _reach(center, width, resolution, inner, outer, min_bins):
    """Resolution, half width of the window and end of the sidebands."""
    if resolution is None:
        return width, inner * width, outer * width
    value = float(resolution(center) if callable(resolution) else resolution)
    if not 0 < value < np.inf:
        raise ValueError(f"resolution must be positive: it is {value:g} at x = {center:g}.")
    inside = inner * value
    # The bins that touch the window are excluded: count min_bins after them
    return value, inside, max(outer * value, inside + (min_bins + 0.5) * width)


class _Candidate(NamedTuple):
    """Fit with one of the degrees; the background is that of the window."""

    degree: int
    chi2: float
    ndf: int
    p_value: float
    n_background: float
    stat_error: float


class _Solution(NamedTuple):
    parameters: np.ndarray
    covariance: np.ndarray
    chi2: float


def _least_squares(A, y, variance):
    scaled = A / np.sqrt(variance)[:, None]
    covariance = np.linalg.inv(scaled.T @ scaled)
    parameters = covariance @ (A.T @ (y / variance))
    return _Solution(parameters, covariance, float(np.sum((y - A @ parameters) ** 2 / variance)))


def _poisson(A, y):
    """Maximum of the Poisson likelihood for the linear prediction ``A p``.

    The chi-square is the likelihood ratio of Baker and Cousins. Returns
    ``None`` if no maximum with positive predictions is found.
    """
    def deviance(mu):
        return 2.0 * float(np.sum(mu - y + xlogy(y, y) - xlogy(y, mu)))

    parameters = _least_squares(A, y, np.maximum(y, 1.0)).parameters
    if np.any(A @ parameters <= 0):
        parameters = np.zeros(A.shape[1])
        parameters[0] = np.sum(y) / np.sum(A[:, 0])
    mu = A @ parameters
    if np.any(mu <= 0):
        return None
    value = deviance(mu)
    rounding = 1e-13 * max(float(np.sum(y)), 1.0)  # of the deviance
    for _ in range(200):
        gradient = A.T @ (y / mu - 1.0)
        covariance = np.linalg.inv(A.T @ (A / mu[:, None]))
        step = covariance @ gradient
        if gradient @ step < 1e-8:  # far less than the statistical error
            return _Solution(parameters, covariance, value)
        size = 1.0
        while size > 1e-8:
            trial = A @ (parameters + size * step)
            if np.all(trial > 0) and deviance(trial) <= value + rounding:
                break
            size *= 0.5
        else:
            return None
        parameters = parameters + size * step
        mu, value = trial, deviance(trial)
    return None


def _degrees(degree):
    values = np.atleast_1d(degree)
    if (values.ndim != 1 or values.size == 0 or values.dtype.kind not in "iu"
            or np.any(values < 0)):
        raise ValueError("degree must be a non-negative integer or a list of them.")
    return sorted({int(d) for d in values})


class SidebandFit:
    """Background in a window around ``center``, from the bins on its sides.

    Parameters
    ----------
    histogram : Histogram1D
    center : float
        Position of the possible signal.
    inner, outer : float, default 3 and 15
        The signal window extends to ``inner * resolution`` from the center:
        all the bins that it touches are excluded from the fit. The sidebands
        go from there to ``outer * resolution``, for the centers of the bins.
    resolution : float or callable, optional
        Standard deviation of the signal, in units of x, or a function that
        gives it at x. By default the width of the bin at the center:
        ``inner`` and ``outer`` are then numbers of bins on each side.
    min_bins : int, default 9
        With a ``resolution``, extend each sideband to at least this number of
        bins, when the signal is much narrower than the bins.
    degree : int or list of int, default (1, 2, 3, 4, 5)
        Degree of the polynomial. With several values the data choose.
    selection : {"likelihood-ratio", "chi2"}
        With the first, the lowest degree that no higher one improves
        by more than about one standard deviation (p < 0.32). With the second, the degree whose reduced
        chi-square is closest to 1, as in the KLOE analysis.
    method : {"auto", "poisson", "chi2"}
        As in :meth:`Histogram1D.Fit`: Poisson likelihood for unweighted
        counts, otherwise chi-square with the errors of the histogram.
    shape : callable, optional
        Known function of x that multiplies the polynomial, for example the
        distortion due to a resonance. Its error is not included.
    xmin, xmax : float, optional
        Do not use bins outside these limits.
    one_sided : bool, default False
        Accept a center with a sideband on one side only, at the end of the
        histogram. The polynomial is then extrapolated, with degree 3 at most,
        and the errors are much larger. The attribute with the same name tells
        whether this happened.

    Attributes
    ----------
    n_background, stat_error, model_error, error, relative_error : float
        Background events in the window. ``stat_error`` comes from the
        fluctuations of the sidebands; ``model_error`` is the change with a
        polynomial of two more degrees; ``error`` is their sum in quadrature.
    n_observed, significance : float
        Events observed in the window, and their excess in standard deviations.
    data, background : Histogram1D
        The bins of the window, ready for :func:`cls_limit`.
    covariance : ndarray
        Covariance of the bins of ``background``. They are strongly
        correlated: do not add their errors in quadrature.
    degree, chi2, ndf, p_value, reduced_chi2, candidates
        The chosen polynomial, its quality, and all the degrees tried.
    """

    def __init__(self, histogram, center, *, inner=3, outer=15, resolution=None,
                 degree=(1, 2, 3, 4, 5), selection="likelihood-ratio",
                 method="auto", min_bins=9, shape=None, xmin=None, xmax=None, one_sided=False):
        center, inner, outer = float(center), float(inner), float(outer)
        edges, centers = histogram.edges, histogram.centers
        if not edges[0] <= center <= edges[-1]:
            raise ValueError("center is outside the histogram.")
        if not 0 <= inner < outer < np.inf:
            raise ValueError("Require 0 <= inner < outer.")
        if selection not in {"likelihood-ratio", "chi2"}:
            raise ValueError("selection must be 'likelihood-ratio' or 'chi2'.")
        if method not in {"auto", "poisson", "chi2"}:
            raise ValueError("method must be 'auto', 'poisson' or 'chi2'.")
        index = min(int(np.searchsorted(edges, center, side="right")) - 1, centers.size - 1)
        width = edges[index + 1] - edges[index]
        if isinstance(min_bins, bool) or not isinstance(min_bins, (int, np.integer)) or min_bins < 1:
            raise ValueError("min_bins must be a positive integer.")
        resolution, inside, reach = _reach(center, width, resolution, inner, outer, min_bins)
        degrees = _degrees(degree)

        # The limits often fall on the center of a bin: do not let rounding decide
        tolerance = 1e-6 * width
        distance = np.abs(centers - center)
        used = distance <= reach + tolerance
        used &= centers >= (-np.inf if xmin is None else float(xmin) - tolerance)
        used &= centers <= (np.inf if xmax is None else float(xmax) + tolerance)
        window = used & (distance - 0.5 * histogram.widths < inside - tolerance)
        if not np.any(window):
            raise ValueError("The signal window does not contain any bin: increase inner.")
        side = used & ~window

        counts, variance = histogram.counts, histogram.sumw2
        if not (np.all(np.isfinite(counts[used])) and np.all(np.isfinite(variance[used]))):
            raise ValueError("The histogram contains non-finite values.")
        if method == "auto":
            unweighted = np.all(counts[used] >= 0) and np.allclose(variance[used], counts[used])
            method = "poisson" if unweighted else "chi2"
        if method == "chi2":
            side &= variance > 0
        elif np.any(counts[used] < 0):
            raise ValueError("The Poisson likelihood requires non-negative counts.")
        sides = [bool(np.any(centers[side] < center)), bool(np.any(centers[side] > center))]
        self.one_sided = not all(sides)
        if not (any(sides) if one_sided else all(sides)):
            raise ValueError(
                "There must be sidebands on both sides of the window: the "
                "center is too close to the end of the histogram. With "
                "one_sided=True one is enough."
            )
        if self.one_sided:
            # Higher degrees are too unstable in an extrapolation
            degrees = [d for d in degrees if d <= 3] or degrees[:1]
        if method == "poisson" and not np.sum(counts[side]) > 0:
            raise ValueError("The sidebands are empty.")

        self.histogram, self.center = histogram, center
        self.inner, self.outer, self.resolution = inner, outer, resolution
        self.method, self.selection = method, selection
        indices = np.flatnonzero(used)
        self.range = (float(edges[indices[0]]), float(edges[indices[-1] + 1]))
        indices = np.flatnonzero(window)
        self.window = (float(edges[indices[0]]), float(edges[indices[-1] + 1]))

        # Average of each term over each bin. The contents are proportional to
        # the width of the bins, if they are not all equal.
        low, high = self.range
        lower, upper = edges[:-1][used], edges[1:][used]

        def average(k):
            def term(x):
                t = np.clip((2.0 * x - low - high) / (high - low), -1.0, 1.0)
                values = np.cos(k * np.arccos(t))
                return values if shape is None else values * shape(x)

            return _integrate_bins(term, lower, upper) / width

        terms = np.column_stack([average(k) for k in range(max(degrees) + 3)])
        if not np.all(np.isfinite(terms)):
            raise ValueError("shape returned non-finite values.")

        in_side, in_window = side[used], window[used]
        y, v = counts[side], variance[side]
        solutions = {}

        def solve(d):
            """Prediction in all the bins, with its covariance."""
            if d not in solutions:
                solutions[d] = None
                A = terms[:, : d + 1]
                if y.size > d + 1:
                    try:
                        s = (_poisson(A[in_side], y) if method == "poisson"
                             else _least_squares(A[in_side], y, v))
                    except np.linalg.LinAlgError:
                        s = None
                    if s is not None:
                        covariance = A @ s.covariance @ A.T
                        # Rounding can spoil an almost singular matrix
                        if (np.all(np.diag(covariance) > 0)
                                and np.sum(covariance[np.ix_(in_window, in_window)]) > 0):
                            solutions[d] = (A @ s.parameters, covariance, s)
            return solutions[d]

        candidates = []
        for d in degrees:
            if solve(d) is None:
                continue
            prediction, covariance, s = solve(d)
            ndf = y.size - d - 1
            candidates.append(_Candidate(
                d, s.chi2, ndf, float(chi2_distribution.sf(s.chi2, ndf)),
                float(np.sum(prediction[in_window])),
                float(np.sqrt(np.sum(covariance[np.ix_(in_window, in_window)]))),
            ))
        if not candidates:
            raise RuntimeError(
                "No polynomial could be fitted to the sidebands: use wider "
                "sidebands or a lower degree."
            )
        self.candidates = tuple(candidates)
        best = self._select(candidates, selection)
        self.degree, self.chi2, self.ndf = best.degree, best.chi2, best.ndf
        self.p_value = best.p_value
        self.n_background, self.stat_error = best.n_background, best.stat_error
        prediction, covariance, s = solve(best.degree)
        self.parameters = s.parameters

        # Two more degrees: one of them is even, and the odd ones have no effect
        # on a symmetric window
        following = solve(best.degree + 2)
        if following is None and method == "poisson" and y.size > best.degree + 3:
            # With very few events the likelihood can have no maximum with
            # positive predictions: least squares with the errors expected
            # from the chosen polynomial are enough to estimate the change
            A = terms[:, : best.degree + 3]
            following = (A @ _least_squares(A[in_side], y, prediction[in_side]).parameters,)
        if following is None:
            raise RuntimeError(
                f"The error of the model needs a polynomial of degree {best.degree + 2}, "
                "which could not be fitted: use wider sidebands or a lower degree."
            )
        change = following[0] - prediction
        self.model_error = float(abs(np.sum(change[in_window])))

        self._centers, self._prediction = centers[used], prediction
        total = covariance + np.outer(change, change)
        total = 0.5 * (total + total.T)
        self._errors = np.sqrt(np.maximum(np.diag(total), 0.0))
        self.covariance = total[np.ix_(in_window, in_window)]
        window_edges = edges[indices[0]: indices[-1] + 2].copy()
        self.data = Histogram1D(
            counts=counts[window], edges=window_edges, sumw2=variance[window])
        self.background = Histogram1D(
            counts=prediction[in_window], edges=window_edges, errors=self._errors[in_window])
        self.n_observed = float(np.sum(counts[window]))
        self._data_variance = float(np.sum(variance[window]))
        if self.p_value < _POOR:
            warnings.warn(
                f"The sideband fit at {center:g} is poor (p-value = {self.p_value:.2g}): the "
                "errors are not reliable. Reduce outer or allow higher degrees.",
                _PoorFitWarning, stacklevel=2)

    @staticmethod
    def _select(candidates, selection):
        if selection == "chi2":
            return min(candidates, key=lambda c: abs(c.chi2 / c.ndf - 1.0))
        for i, simple in enumerate(candidates):
            if all(chi2_distribution.sf(simple.chi2 - c.chi2, c.degree - simple.degree) >= _LEVEL
                   for c in candidates[i + 1:]):
                return simple

    @property
    def error(self):
        return float(np.hypot(self.stat_error, self.model_error))

    @property
    def relative_error(self):
        return self.error / self.n_background if self.n_background > 0 else float("nan")

    @property
    def reduced_chi2(self):
        return self.chi2 / self.ndf

    @property
    def significance(self):
        """Excess over the background, in standard deviations (approximate)."""
        expected = self.n_background if self.method == "poisson" else self._data_variance
        variance = expected + self.error**2
        if not variance > 0:
            return float("nan")
        return float((self.n_observed - self.n_background) / np.sqrt(variance))

    def confidence_band(self, *, level=0.682689492):
        """Background in all the bins of the fit: ``x, expected, lower, upper``.

        The band includes the error of the model.
        """
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie strictly between 0 and 1.")
        errors = norm.ppf(0.5 * (1.0 + level)) * self._errors
        return (self._centers.copy(), self._prediction.copy(),
                self._prediction - errors, self._prediction + errors)

    def Draw(self, option="", *, ax=None, color=None, label=None):
        """Draw data, background with its 1 sigma band and limits of the window."""
        from ._draw import draw_sidebands
        return draw_sidebands(self, option, ax, color, label)

    def report(self):
        lines = [
            f"Sideband fit at {self.center:g}: window {self.window[0]:g} to "
            f"{self.window[1]:g}, fit from {self.range[0]:g} to {self.range[1]:g}",
            f"Method: {'Poisson likelihood' if self.method == 'poisson' else 'chi-square'}",
            "",
            f"{'Degree':>6}  {'chi2/ndf':>12}  {'p-value':>8}  {'Background':>11}  {'Stat. error':>11}",
        ]
        for c in self.candidates:
            lines.append(
                f"{c.degree:>6}  {f'{c.chi2:.1f}/{c.ndf}':>12}  {c.p_value:>8.3f}  "
                f"{c.n_background:>11.5g}  {c.stat_error:>11.3g}"
                + ("  <- chosen" if c.degree == self.degree else ""))
        return "\n".join(lines + [
            "",
            f"Background   : {self.n_background:.5g} +/- {self.stat_error:.3g} (stat) "
            f"+/- {self.model_error:.3g} (model)",
            f"Total error  : {self.error:.3g} ({100 * self.relative_error:.2g}%)",
            f"Observed     : {self.n_observed:.5g}  ({self.significance:+.1f} standard deviations)",
        ])

    def __repr__(self):
        return (f"SidebandFit(center={self.center:g}, degree={self.degree}, "
                f"n_background={self.n_background:.5g}, error={self.error:.3g})")


def _consecutive_bins(histogram, centers):
    """Indices of the bins of the centers, which must follow one another."""
    bins = np.searchsorted(histogram.edges, centers, side="right") - 1
    bins = np.minimum(bins, histogram.n_bins - 1)
    if np.any(np.diff(bins) != 1):
        raise ValueError("The centers must be in consecutive bins, in increasing order.")
    return bins


class SidebandScan:
    """Results of :func:`sideband_scan`, as arrays with one value per center.

    ``fits`` contains the :class:`SidebandFit` objects. Nearby centers share
    most of their sidebands, so that their results are correlated.
    """

    _COLUMNS = ("center", "n_observed", "n_background", "stat_error", "model_error",
                "error", "relative_error", "significance", "degree", "reduced_chi2", "p_value", "one_sided",
                "resolution")

    def __init__(self, fits):
        self.fits = tuple(fits)
        for name in self._COLUMNS:
            setattr(self, name, np.array([getattr(fit, name) for fit in self.fits]))

    def __len__(self):
        return len(self.fits)

    def __iter__(self):
        return iter(self.fits)

    def __getitem__(self, index):
        return self.fits[index]

    @property
    def background(self):
        """Background in the bin at each center, as a histogram.

        Each bin comes from a fit that ignores the bins around it. The
        centers must be in consecutive bins, as they are by default. The
        errors include the model; nearby bins are correlated.
        """
        source = self.fits[0].histogram
        bins = _consecutive_bins(source, self.center)
        inside = [int(np.argmin(np.abs(fit.background.centers - source.centers[i])))
                  for fit, i in zip(self.fits, bins)]
        return Histogram1D(
            counts=[fit.background.counts[k] for fit, k in zip(self.fits, inside)],
            errors=[fit.background.errors[k] for fit, k in zip(self.fits, inside)],
            edges=source.edges[bins[0]: bins[-1] + 2].copy(),
        )

    def Draw(self, option="", *, ax=None, color=None, label=None):
        """Draw the data and the background with its 1 sigma band.

        Bins with one sideband only are outside the vertical lines.
        """
        from ._draw import draw_sideband_scan
        return draw_sideband_scan(self, option, ax, color, label)

    def report(self):
        both = ~self.one_sided
        lines = [f"Sideband scan: {len(self)} positions from {self.center[0]:g} to {self.center[-1]:g}"]
        for name, chosen in (("Two sidebands", both), ("One sideband", ~both)):
            if np.any(chosen):
                errors = 100 * self.relative_error[chosen]
                lines.append(
                    f"{name:<14}: {np.sum(chosen)} positions, error on the background "
                    f"{np.median(errors):.2g}% (median), {np.max(errors):.2g}% (largest)")
        k = int(np.argmax(np.abs(self.significance)))
        return "\n".join(lines + [
            f"Poor fits     : {np.sum(self.p_value < _POOR)} (p-value < {_POOR})",
            f"Largest change: {self.significance[k]:+.1f} standard deviations at {self.center[k]:g} "
            "(local)",
        ])

    def save(self, path):
        """Write a text file with one line per center and named columns."""
        np.savetxt(path, np.column_stack([getattr(self, name) for name in self._COLUMNS]),
                   fmt="%.8g", header=" ".join(self._COLUMNS))

    def __repr__(self):
        return f"SidebandScan({len(self)} centers)"


def sideband_scan(histogram, resolution=None, centers=None, *, one_sided=True, **options):
    """Background of a whole spectrum: :class:`SidebandFit` at every bin.

    Parameters
    ----------
    histogram : Histogram1D
    resolution : float or callable, optional
        Standard deviation of the signal, in units of x, or a function that
        gives it at each x. By default the width of the bins.
    centers : array-like, optional
        Positions to study; by default the centers of all the bins.
    one_sided : bool, default True
        Include the ends of the histogram, where there is only one sideband.
        With ``False`` and without ``centers``, only the bins with complete
        sidebands are used.
    **options
        The other options of :class:`SidebandFit`.

    Returns
    -------
    SidebandScan
    """
    if centers is None:
        x, widths = histogram.centers, histogram.widths
        low = -np.inf if options.get("xmin") is None else float(options["xmin"])
        high = np.inf if options.get("xmax") is None else float(options["xmax"])
        tolerance = 1e-6 * widths
        inside = (x >= low - tolerance) & (x <= high + tolerance)
        if not np.any(inside):
            raise ValueError("No bins between xmin and xmax.")
        centers = x[inside]
        if not one_sided:
            sizes = [options.get(name, default)
                     for name, default in (("inner", 3), ("outer", 15), ("min_bins", 9))]
            reach = np.array([_reach(c, w, resolution, *sizes)[2]
                              for c, w in zip(centers, widths[inside])]) - tolerance[inside]
            centers = centers[(centers - reach >= centers[0]) & (centers + reach <= centers[-1])]
            if centers.size == 0:
                raise ValueError("No bin has complete sidebands: reduce outer or use one_sided=True.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", _PoorFitWarning)  # one warning for all
        scan = SidebandScan([
            SidebandFit(histogram, c, resolution=resolution, one_sided=one_sided, **options)
            for c in np.atleast_1d(centers)
        ])
    poor = int(np.sum(scan.p_value < _POOR))
    if poor > max(1, 0.03 * len(scan)):
        warnings.warn(
            f"{poor} of {len(scan)} sideband fits are poor (p-value < {_POOR}): the errors "
            "are not reliable. Reduce outer or allow higher degrees.",
            _PoorFitWarning, stacklevel=2)
    return scan


__all__ = ["SidebandFit", "SidebandScan", "sideband_scan"]
