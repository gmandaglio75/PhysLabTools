"""Upper limits with the CLs method, as with ROOT's ``TLimit``.

The test statistic is the likelihood ratio of the signal + background and
background-only hypotheses (T. Junk, Nucl. Instrum. Meth. A 434, 435 (1999)).
Its distribution is computed with a Fourier transform instead of simulated
experiments, so the results have no statistical noise.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

_BANDS = norm.cdf([0.0, -2.0, -1.0, 1.0, 2.0])  # median first


class CLsResult(NamedTuple):
    """Confidence levels of a tested signal, with the names used in ROOT."""

    CLs: float
    CLb: float
    CLsb: float


class CLsLimit(NamedTuple):
    """Upper limit on the signal strength, see :func:`cls_limit`.

    ``observed`` is ``None`` when no data were given. ``expected`` is the
    median for experiments without signal; 68% and 95% of them give a limit
    within ``band_1sigma`` and ``band_2sigma``.
    """

    observed: float | None
    expected: float
    band_1sigma: tuple[float, float]
    band_2sigma: tuple[float, float]
    confidence_level: float

    def report(self):
        lines = [f"CLs upper limit at {100 * self.confidence_level:g}% confidence level"]
        if self.observed is not None:
            lines.append(f"Observed        : {self.observed:.4g}")
        return "\n".join(lines + [
            f"Expected        : {self.expected:.4g}",
            f"Expected, 68%   : {self.band_1sigma[0]:.4g} to {self.band_1sigma[1]:.4g}",
            f"Expected, 95%   : {self.band_2sigma[0]:.4g} to {self.band_2sigma[1]:.4g}",
        ])


def _contents(values, name, edges):
    """Contents of a histogram, or of an array or number."""
    own = getattr(values, "edges", None)
    if own is not None:
        if edges and not (edges[0].shape == own.shape and np.allclose(edges[0], own)):
            raise ValueError("The histograms must have the same bins.")
        edges.append(own)
        values = values.counts
    values = np.atleast_1d(np.asarray(values, dtype=float))
    if values.ndim != 1 or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f"{name} must contain finite, non-negative bin contents.")
    return values


class _Counting:
    """Distribution of the likelihood ratio for a given signal."""

    def __init__(self, data, background, signal, background_error, signal_error):
        edges = []
        self.background = _contents(background, "background", edges)
        self.signal = _contents(signal, "signal", edges)
        self.data = None if data is None else _contents(data, "data", edges)
        arrays = [self.background, self.signal] + ([] if data is None else [self.data])
        if len({a.shape for a in arrays}) != 1:
            raise ValueError("data, background and signal must have the same number of bins.")
        if not np.sum(self.signal) > 0:
            raise ValueError("The signal is empty.")
        if self.data is not None and np.any(self.data != np.round(self.data)):
            raise ValueError("data must contain unweighted counts.")
        for name, error in (("background", background_error), ("signal", signal_error)):
            if not np.isfinite(error) or error < 0:
                raise ValueError(f"{name}_error must be a non-negative relative error.")
        self.background_error = float(background_error)
        self.signal_error = float(signal_error)

    @staticmethod
    def _average(exponent, error, spread):
        """Mean of ``exp(exponent * (1 + error * z))`` for a Gaussian z.

        ``spread`` is the effect of the error divided by the statistical
        width. Negative yields are excluded.
        """
        factors, weights = np.ones(1), np.ones(1)
        if error > 0:
            # Steps of one statistical width are enough for a smooth sum
            lowest = max(-5.0, -1.0 / error)
            edges = np.linspace(lowest, 5.0, max(40, int(np.ceil(10 * spread))) + 1)
            z = 0.5 * (edges[1:] + edges[:-1])
            factors, weights = 1.0 + error * z, np.exp(-0.5 * z**2)
            weights /= np.sum(weights)
        # With many events almost all terms vanish: skip them
        used = np.flatnonzero(exponent.real > -40.0 / max(factors[0], 0.05))
        small, total = exponent[used], np.zeros(used.size, dtype=complex)
        for factor, weight in zip(factors, weights):
            total += weight * np.exp(factor * small)
        result = np.zeros_like(exponent)
        result[used] = total
        return result

    def levels(self, strength):
        """Confidence levels for the data and for the expected quantiles.

        Returns arrays CLsb and CLb; the first value is for the data (NaN
        without data), the others for ``_BANDS``.
        """
        b, s = self.background, strength * self.signal
        # Each event counts as ln(1 + s/b). Any weights give a valid test, so
        # empty background bins can use a small number instead of zero.
        weights = np.log1p(s / np.maximum(b, 1e-3))
        relative = weights / np.max(weights)

        # Weights are rounded to integers. The probabilities stay exact: only
        # the weights change, too little to affect the sensitivity.
        width = np.sqrt(np.sum((b + s) * relative**2))
        scale = int(np.clip(2000.0 / max(width, 1e-9), 20, 2000))
        k = np.rint(scale * relative).astype(int)

        mean_b, mean_s = np.sum(b * k), np.sum(s * k)
        sigma = np.sqrt(np.sum((b + s) * k**2.0))
        shift_b, shift_s = self.background_error * mean_b, self.signal_error * mean_s
        margin = 9.0 * sigma + 5.0 * (shift_b + shift_s) + 30.0 * scale
        low = int(max(0.0, np.floor(mean_b - margin)))
        size = 2 ** int(np.ceil(np.log2(mean_b + mean_s + margin - low + 2)))

        def exponent(yields):
            folded = np.bincount(k % size, weights=yields, minlength=size)
            return np.fft.rfft(folded) - np.sum(yields)

        only_b = self._average(exponent(b), self.background_error, shift_b / sigma)
        both = only_b * self._average(exponent(s), self.signal_error, shift_s / sigma)

        def cumulative(transform):
            # The distribution is periodic: start from the lowest value needed
            p = np.roll(np.fft.irfft(transform, size), -(low % size))
            return np.clip(np.cumsum(np.clip(p, 0.0, None)), 0.0, 1.0)

        cdf_b, cdf_sb = cumulative(only_b), cumulative(both)
        index = np.searchsorted(cdf_b, _BANDS * (1.0 - 1e-12)).clip(0, size - 1)
        clsb, clb = np.full(6, np.nan), np.full(6, np.nan)
        clsb[1:], clb[1:] = cdf_sb[index], cdf_b[index]
        if self.data is not None:
            x = int(np.sum(self.data * k)) - low
            # Probability without signal of a result at least as signal-like
            self.p_value = 1.0 - float(cdf_b[min(x, size) - 1]) if x > 0 else 1.0
            if x >= size:
                clsb[0] = clb[0] = 1.0
            elif x < 0:
                clsb[0] = clb[0] = 0.0
            else:
                clsb[0], clb[0] = cdf_sb[x], cdf_b[x]
        return clsb, clb


def _ratio(clsb, clb):
    # Below this value the probabilities are dominated by rounding errors
    if np.any(clb < 1e-11):
        raise ValueError(
            "The data are far below the expected background: CLs cannot be "
            "computed. Check the background."
        )
    return np.minimum(clsb / clb, 1.0)


def cls_test(data, background, signal, *, background_error=0.0, signal_error=0.0):
    """Confidence levels for a given signal, like ``TLimit::ComputeLimit``.

    The signal is excluded at 90% confidence level if ``CLs < 0.1``. The
    arguments are those of :func:`cls_limit`, but here ``signal`` contains the
    events expected from the theory being tested.

    Returns
    -------
    CLsResult
        ``CLsb`` and ``CLb`` are the probabilities, with and without signal,
        of a result not more signal-like than the data; ``CLs = CLsb / CLb``.
    """
    if data is None:
        raise ValueError("data are required.")
    counting = _Counting(data, background, signal, background_error, signal_error)
    clsb, clb = counting.levels(1.0)
    return CLsResult(float(_ratio(clsb[:1], clb[:1])[0]), float(clb[0]), float(clsb[0]))


def cls_limit(data, background, signal, *, confidence_level=0.9,
              background_error=0.0, signal_error=0.0):
    """Upper limit on a signal with the CLs method.

    The limit is the number by which ``signal`` must be multiplied to be
    excluded. If ``signal`` is normalized to one event, it is a number of
    events.

    Parameters
    ----------
    data : Histogram1D, array-like, int or None
        Observed counts. With ``None`` only the expected limit is computed.
    background : Histogram1D, array-like or float
        Events expected from the background in each bin.
    signal : Histogram1D, array-like or float
        Shape of the signal in the same bins.
    confidence_level : float, default 0.9
    background_error, signal_error : float, default 0
        Relative errors on the normalizations, for example 0.05 for 5%. They
        are Gaussian, common to all bins and independent of each other, and
        are averaged over as in ``TLimit``.

    Returns
    -------
    CLsLimit

    Notes
    -----
    The method is conservative: the limit is above the true signal in at
    least the stated fraction of experiments. Events outside the range of the
    histograms are ignored. ``background_error`` describes the normalization
    only, not the shape.
    """
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1.")
    counting = _Counting(data, background, signal, background_error, signal_error)
    alpha = 1.0 - confidence_level
    cache = {}

    def excess(strength, i):
        if strength not in cache:
            clsb, clb = counting.levels(strength)
            values = np.full(6, np.nan)
            first = 0 if data is not None else 1
            values[first:] = _ratio(clsb[first:], clb[first:])
            cache[strength] = values - alpha
        return cache[strength][i]

    s, b = counting.signal, counting.background
    unit = 1.0 / np.sqrt(np.sum(s**2 / (b + s / np.sum(s))))  # approximate error

    def solve(i):
        high = unit
        while excess(high, i) > 0:
            high *= 2.0
            if high > 1e9 * unit:
                raise RuntimeError("No upper limit was found.")
        low = 0.5 * high
        while excess(low, i) < 0:
            low *= 0.5
        return float(brentq(excess, low, high, args=(i,), xtol=1e-7 * high, rtol=1e-6))

    median, low2, low1, high1, high2 = (solve(i) for i in range(1, 6))
    return CLsLimit(
        None if data is None else solve(0), median, (low1, high1), (low2, high2),
        float(confidence_level),
    )


__all__ = ["cls_limit", "cls_test", "CLsLimit", "CLsResult"]
