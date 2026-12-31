"""Search for a narrow signal along a spectrum, with the background from the sidebands.

At each position the background is that of :class:`SidebandFit`; its error
includes the changes of the result with different settings of the fit.
"""
from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.optimize import brentq
from scipy.stats import norm

from .cls import _BANDS, _Counting, cls_limit
from .histogram import Histogram1D
from .sidebands import (
    _POOR, SidebandFit, _consecutive_bins, _degrees, _PoorFitWarning, sideband_scan,
)

# Background in the window above which the Gaussian approximation is used
_MANY = 5000
_STEPS = np.linspace(-1.0, 1.0, 21)


def _default_variations(options):
    """Other reasonable choices for the settings of the fit."""
    inner, outer = float(options.get("inner", 3)), float(options.get("outer", 15))
    degrees = _degrees(options.get("degree", (1, 2, 3, 4, 5)))
    changes = [{"outer": factor * outer} for factor in (0.75, 0.875, 1.125, 1.25, 1.5)]
    changes += [{"inner": inner + step} for step in (-1.0, -0.5, 0.5)]
    if len(degrees) > 1:
        other = {"likelihood-ratio": "chi2", "chi2": "likelihood-ratio"}
        changes.append({"degree": degrees[-1]})
        changes.append({"selection": other[options.get("selection", "likelihood-ratio")]})
    return [c for c in changes
            if 0 < c.get("inner", inner) < c.get("outer", outer)]


class _Excess(NamedTuple):
    """Excess in a window; each bin has the weight signal / background."""

    fraction: float  # excess / background
    variance: float  # of fraction, without the error on the background
    signal: float  # fraction for one signal event
    signal_variance: float  # added to variance by one signal event


def _excess(fit, expected):
    b = fit.background.counts
    if not np.mean(b) > 0:
        raise ValueError(f"The background at {fit.center:g} is not positive.")
    b = np.maximum(b, 1e-3 * np.mean(b))
    w = expected / b
    total = np.sum(w * b)
    return _Excess(
        float(np.sum(w * (fit.data.counts - fit.background.counts)) / total),
        float(np.sum(w**2 * b) / total**2),
        float(np.sum(w * expected) / total),
        float(np.sum(w**2 * expected) / total**2),
    )


def _gaussian_limits(excess, error, confidence_level):
    """Observed limit and those of ``_BANDS``, for many events."""
    def width(strength):
        return np.sqrt(excess.variance + strength * excess.signal_variance + error**2)

    alpha, unit = 1.0 - confidence_level, width(0.0) / excess.signal

    def solve(value):
        # Logarithms: with a large deficit both probabilities are tiny
        target = np.log(alpha) + norm.logcdf(value / width(0.0))

        def difference(strength):
            return norm.logcdf((value - strength * excess.signal) / width(strength)) - target

        high = unit
        while difference(high) > 0:
            high *= 2.0
        return brentq(difference, 0.0, high, rtol=1e-8)

    return [solve(excess.fraction)] + [solve(z * width(0.0)) for z in norm.ppf(_BANDS)]


class GlobalPValue(NamedTuple):
    """Probability, without signal, of an excess as large anywhere in the search.

    ``error`` is due to the number of simulated spectra. ``width`` is the
    standard deviation of the local significance in them: below 1 the local
    p-values and the limits are conservative, above 1 they are optimistic.
    """

    p_value: float
    error: float
    center: float
    width: float
    n_toys: int

    def report(self):
        return "\n".join([
            f"Global p-value of the excess at {self.center:g}: {self.p_value:.2g} "
            f"+/- {self.error:.1g} ({self.n_toys} simulated spectra)",
            f"Width of the local significance: {self.width:.2f} (1 if the errors are exact)",
        ])


class SidebandLimits:
    """Results of :func:`sideband_limits`, as arrays with one value per center.

    Attributes
    ----------
    center : ndarray
    observed, expected : ndarray
        Upper limits on the number of signal events.
    band_1sigma, band_2sigma : ndarray, shape (n, 2)
        Intervals that contain 68% and 95% of the limits without signal.
    p_value, significance : ndarray
        Local probability of an excess at least as large without signal, and
        the same in standard deviations.
    n_signal, error : ndarray
        Number of signal events that best describes the excess, and its error.
    fit_error, systematic, background_error : ndarray
        Relative errors on the background: from the fit, from the variations
        of its settings, and their sum in quadrature.
    bin_fraction : ndarray
        Fraction of the signal in the bin at its center. Multiplied by it, a
        limit becomes the height of the peak, in counts per bin.
    n_variations : ndarray
        Variations with a good fit, used for ``systematic``.
    scan : SidebandScan
        The nominal fits.
    """

    _COLUMNS = ("center", "observed", "expected", "p_value", "significance", "n_signal",
                "error", "fit_error", "systematic", "background_error", "bin_fraction",
                "n_variations")

    def __len__(self):
        return self.center.size

    def __repr__(self):
        return f"SidebandLimits({len(self)} centers)"

    def histogram(self, name="observed", *, per_bin=False):
        """One of the arrays as a histogram, with the bins of the data.

        With ``per_bin`` the values are multiplied by ``bin_fraction``: this
        is the largest number of signal events in the bin at the center of the
        signal, to be compared with the data. Each bin is a separate
        hypothesis: do not add them.
        """
        if name not in self._COLUMNS:
            raise ValueError(f"name must be one of: {', '.join(self._COLUMNS)}.")
        source = self.scan.fits[0].histogram
        bins = _consecutive_bins(source, self.center)
        values = np.asarray(getattr(self, name), dtype=float)
        return Histogram1D(counts=values * self.bin_fraction if per_bin else values,
                           errors=np.zeros(values.size),
                           edges=source.edges[bins[0]: bins[-1] + 2].copy())

    def _smooth(self, values):
        """Mean within one standard deviation of the signal from each center."""
        x = self.center[:, None] + _STEPS * self.scan.resolution[:, None]
        return np.mean(np.interp(x, self._grid, values), axis=1)

    def _score(self, histogram):
        """Local significance for other data, with the same systematic error."""
        errors, excesses = [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", _PoorFitWarning)
            for x, expected in zip(self._grid, self._expected):
                fit = SidebandFit(histogram, x, **self._options)
                errors.append(fit.relative_error**2)
                excesses.append(_excess(fit, expected))
        variance = self._smooth(np.array(errors)) + self.systematic**2
        chosen = [excesses[i] for i in self._index]
        return np.array([e.fraction / np.sqrt(e.variance + v) for e, v in zip(chosen, variance)])

    def global_p_value(self, n_toys=200, *, background=None, rng=None):
        """Take into account that the search looks at many positions.

        Spectra without signal are simulated and scanned like the data; the
        result is the fraction of them with an excess as significant as the
        largest one of the data, at any center.

        Parameters
        ----------
        n_toys : int, default 200
        background : Histogram1D, array-like or callable, optional
            Expected counts in the bins of the whole histogram, or a function
            that gives them at the center of each bin. By default a smooth
            curve fitted to the data: it also follows, in part, a real signal.
        rng : numpy.random.Generator, int or None

        Returns
        -------
        GlobalPValue
        """
        if isinstance(n_toys, bool) or not isinstance(n_toys, (int, np.integer)) or n_toys < 1:
            raise ValueError("n_toys must be a positive integer.")
        source = self.scan.fits[0].histogram
        if background is None:
            errors = np.sqrt(np.maximum(source.counts, 1.0))
            mean = UnivariateSpline(source.centers, source.counts, w=1.0 / errors,
                                    k=min(5, source.n_bins - 1), s=source.n_bins)(source.centers)
        elif callable(background):
            mean = background(source.centers)
        else:
            mean = getattr(background, "counts", background)
        mean = np.asarray(mean, dtype=float)
        if mean.shape != source.counts.shape or not np.all(np.isfinite(mean)):
            raise ValueError("background must give a finite value for each bin of the histogram.")
        mean = np.maximum(mean, 0.0)
        rng = np.random.default_rng(rng)
        observed = self._score(source)
        largest = int(np.argmax(observed))
        scores, failed = [], 0
        while len(scores) < n_toys:
            try:
                scores.append(self._score(
                    Histogram1D(counts=rng.poisson(mean), edges=source.edges)))
            except (RuntimeError, ValueError):
                failed += 1  # an empty sideband, with very few events
                if failed > max(10, 0.05 * n_toys):
                    raise RuntimeError("Too many simulated spectra cannot be fitted: "
                                       "there are too few events.") from None
        scores = np.array(scores)
        # The data count as one of the spectra: the p-value is never zero
        p = (np.sum(scores.max(axis=1) >= observed[largest]) + 1) / (n_toys + 1)
        return GlobalPValue(float(p), float(np.sqrt(p * (1 - p) / n_toys)),
                            float(self.center[largest]), float(np.std(scores)), int(n_toys))

    def Draw(self, option="", *, ax=None, color=None, label=None):
        """Draw the limits, with the expected ones and their 1 and 2 sigma bands.

        With ``"B"`` the limits are in counts per bin, as the data. With
        ``"P"`` draw the local p-values, with lines at 1, 2 and 3 sigma.
        """
        from ._draw import draw_sideband_limits
        return draw_sideband_limits(self, option, ax, color, label)

    def report(self):
        k = int(np.argmin(self.p_value))
        return "\n".join([
            f"Search for a signal: {len(self)} positions from {self.center[0]:g} to {self.center[-1]:g}",
            f"Error on the background : {100 * np.median(self.background_error):.2g}% (median): "
            f"fit {100 * np.median(self.fit_error):.2g}%, "
            f"variations {100 * np.median(self.systematic):.2g}%",
            f"Upper limits, {100 * self.confidence_level:g}% CL    : {np.median(self.observed):.4g} "
            f"observed, {np.median(self.expected):.4g} expected (medians)",
            f"Largest excess          : {self.significance[k]:.1f} standard deviations at "
            f"{self.center[k]:g}, local p-value {self.p_value[k]:.2g}",
        ])

    def save(self, path):
        """Write a text file with one line per center and named columns."""
        bands = ("band_1sigma_low", "band_1sigma_high", "band_2sigma_low", "band_2sigma_high")
        np.savetxt(path, np.column_stack([getattr(self, name) for name in self._COLUMNS]
                                         + [self.band_1sigma, self.band_2sigma]),
                   fmt="%.8g", header=" ".join(self._COLUMNS + bands))


def sideband_limits(histogram, resolution=None, centers=None, *, signal=None, variations=None,
                    confidence_level=0.9, calculation="auto", one_sided=False, **options):
    """Upper limits and p-values for a narrow signal at every position.

    Parameters
    ----------
    histogram : Histogram1D
        Unweighted counts.
    resolution, centers, one_sided
        As in :func:`sideband_scan`, but by default only the bins with
        complete sidebands are used.
    signal : callable, optional
        ``signal(edges, center)`` returns the events expected in each bin for
        one produced event. By default a Gaussian with the ``resolution``.
    variations : bool or list of dict, optional
        Other settings of the fit, for example ``[{"outer": 10}, {"degree":
        4}]``. The systematic error is the root mean square of the changes in
        the background. ``True`` uses a standard list. By default there is no
        systematic error.
    confidence_level : float, default 0.9
    calculation : {"auto", "exact", "gaussian"}
        ``"exact"`` uses :func:`cls_limit`, slow with many events;
        ``"gaussian"`` is an approximation, chosen by ``"auto"`` if all the
        windows contain at least 5000 background events.
    **options
        The other options of :class:`SidebandFit`, for the nominal fit.

    Returns
    -------
    SidebandLimits

    Notes
    -----
    The error of the fit changes at random between nearby positions, and where
    it is too small the limits are too strong. It is therefore averaged, in
    quadrature, within one ``resolution`` of each position. The variations use
    partly different data, so that they also contain statistical fluctuations:
    the systematic error is conservative. Where the data are more than 6
    standard deviations below the background the Gaussian calculation is
    always used.
    """
    if calculation not in {"auto", "exact", "gaussian"}:
        raise ValueError("calculation must be 'auto', 'exact' or 'gaussian'.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1.")
    counts = histogram.counts
    if (np.any(counts < 0) or np.any(counts != np.round(counts))
            or not np.allclose(histogram.sumw2, counts)):
        raise ValueError("The histogram must contain unweighted counts.")
    if variations is None or variations is False:
        variations = []
    elif variations is True:
        variations = _default_variations(options)
    variations = [dict(v) for v in variations]
    if any("resolution" in v for v in variations):
        raise ValueError("resolution cannot be varied: it also changes the signal.")
    if centers is not None:
        centers = np.unique(np.asarray(centers, dtype=float))

    scan = sideband_scan(histogram, resolution, centers, one_sided=one_sided, **options)
    result = SidebandLimits()
    result.scan, result.center = scan, scan.center
    result.confidence_level = float(confidence_level)
    result.variations = tuple(variations)
    options = {**options, "resolution": resolution, "one_sided": one_sided}
    result._options = options

    def expected(fit):
        edges = fit.background.edges
        if signal is None:
            values = np.diff(norm.cdf(edges, fit.center, fit.resolution))
        else:
            values = signal(edges, fit.center)
            values = np.asarray(getattr(values, "counts", values), dtype=float)
        if (values.shape != fit.data.counts.shape or not np.all(np.isfinite(values))
                or np.any(values < 0) or not np.sum(values) > 0):
            raise ValueError(f"signal must return non-negative events for each bin, not all zero: "
                             f"check it at {fit.center:g}.")
        return values

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", _PoorFitWarning)  # sideband_scan has already warned

        # The averages also need the bins next to the centers
        nominal = {fit.center: (fit, expected(fit)) for fit in scan.fits}
        x = histogram.centers
        distance = np.abs(x[:, None] - scan.center)
        near = np.any(distance < scan.resolution + histogram.widths[:, None], axis=1)
        near &= ~np.any(distance < 1e-6 * histogram.widths[:, None], axis=1)
        for c in x[near]:
            try:
                fit = SidebandFit(histogram, c, **options)
                nominal[fit.center] = (fit, expected(fit))
                _excess(*nominal[fit.center])
            except (ValueError, RuntimeError):
                nominal.pop(float(c), None)  # no fit or no signal here
        result._grid = np.array(sorted(nominal))
        result._index = np.searchsorted(result._grid, result.center)
        result._expected = [nominal[c][1] for c in result._grid]
        excesses = [_excess(*nominal[c]) for c in result._grid]

        squares, used = np.zeros(result._grid.size), np.zeros(result._grid.size, dtype=int)
        for change in variations:
            for i, c in enumerate(result._grid):
                try:
                    fit = SidebandFit(histogram, c, **{**options, **change})
                except RuntimeError:
                    continue
                except ValueError as error:
                    if "sidebands" in str(error) or "window" in str(error):
                        continue  # no room for this variation
                    raise
                if fit.p_value >= _POOR:
                    squares[i] += (_excess(fit, expected(fit)).fraction - excesses[i].fraction) ** 2
                    used[i] += 1
    if variations and np.any(used[result._index] == 0):
        raise RuntimeError("At some positions none of the variations gives a good fit: "
                           "choose different variations or centers.")

    fit_errors = np.array([nominal[c][0].relative_error for c in result._grid])
    result.fit_error = np.sqrt(result._smooth(fit_errors**2))
    good = used > 0
    result.systematic = np.zeros(len(result))
    if variations:
        mean = np.interp(result._grid, result._grid[good], squares[good] / used[good])
        result.systematic = np.sqrt(result._smooth(mean))
    result.n_variations = used[result._index]
    result.background_error = np.hypot(result.fit_error, result.systematic)

    if calculation == "auto":
        calculation = "gaussian" if np.min(scan.n_background) >= _MANY else "exact"
    result.calculation = calculation
    limits, p_values, n_signal, errors, fractions = [], [], [], [], []
    for fit, i, error in zip(scan.fits, result._index, result.background_error):
        e, shape = excesses[i], result._expected[i]
        width = float(np.hypot(np.sqrt(e.variance), error))
        n_signal.append(e.fraction / e.signal)
        errors.append(width / e.signal)
        k = int(np.clip(np.searchsorted(fit.data.edges, fit.center, side="right") - 1,
                        0, shape.size - 1))
        fractions.append(shape[k])
        # cls_limit refuses data more than 6 sigma below the background, which
        # happen beside a strong signal: they must not stop the search
        if calculation == "gaussian" or e.fraction < -6.0 * width:
            limits.append(_gaussian_limits(e, error, confidence_level))
            p_values.append(float(norm.sf(e.fraction / width)))
        else:
            b = np.maximum(fit.background.counts, 1e-3 * np.mean(fit.background.counts))
            limit = cls_limit(fit.data.counts, b, shape, confidence_level=confidence_level,
                              background_error=error)
            limits.append([limit.observed, limit.expected, limit.band_2sigma[0],
                           limit.band_1sigma[0], limit.band_1sigma[1], limit.band_2sigma[1]])
            counting = _Counting(fit.data.counts, b, shape, error, 0.0)
            counting.levels(1e-3 * width / e.signal)  # weights for a small signal
            p_values.append(counting.p_value)
    limits = np.array(limits)
    result.observed, result.expected = limits[:, 0], limits[:, 1]
    result.band_1sigma, result.band_2sigma = limits[:, [3, 4]], limits[:, [2, 5]]
    result.p_value = np.clip(p_values, 1e-300, 1.0)
    result.significance = norm.isf(np.minimum(result.p_value, 1.0 - 1e-16))
    result.n_signal, result.error = np.array(n_signal), np.array(errors)
    result.bin_fraction = np.array(fractions)
    return result


__all__ = ["GlobalPValue", "SidebandLimits", "sideband_limits"]
