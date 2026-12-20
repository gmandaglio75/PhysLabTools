"""Peaks in spectra: background, search and fit of several peaks.

What ``TSpectrum`` does in ROOT, with two differences: a peak is accepted when
it stands out from the statistical fluctuations by ``threshold`` standard
deviations, not by a fraction of the highest peak; and the fit of the peaks
gives directly the number of events of each one, with its error::

    background = h.background(iterations=20)        # SNIP, as TSpectrum::Background
    peaks = h.find_peaks(sigma=2.5)                  # sigma in units of x
    fit = peaks.Fit(background="pol1")               # Gaussian peaks plus background
    fit.areas, fit.area_errors                       # events in each peak
"""
from __future__ import annotations

import numpy as np

from .function import Function1D, FunctionType, expo, pol0, pol1, pol2, pol3
from .histogram_fit import HistogramFit

_BACKGROUNDS = {"pol0": pol0, "pol1": pol1, "pol2": pol2, "pol3": pol3, "expo": expo}
_WIDTHS = ("free", "common", "sqrt")


# --- helpers -------------------------------------------------------------------

def _bin_width(histogram):
    """Width of the bins, which must all be equal."""
    widths = histogram.widths
    if not np.allclose(widths, widths[0], rtol=1e-6, atol=0):
        raise ValueError("Peak search and background need bins of equal width.")
    return float(widths[0])


def _gaussian_kernel(width):
    """Normalized Gaussian of standard deviation ``width`` bins, out to 3 widths."""
    half = max(1, int(np.ceil(3 * width)))
    j = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (j / width) ** 2)
    return kernel / kernel.sum()


def _filter(values, kernel):
    """Correlate with a kernel of odd length, mirroring the ends."""
    values = np.asarray(values, dtype=float)
    half = len(kernel) // 2
    if values.size < 2:
        return values * kernel.sum()
    index = np.abs(np.arange(-half, values.size + half))
    index = np.where(index >= values.size, 2 * (values.size - 1) - index, index)
    return np.correlate(values[np.clip(index, 0, values.size - 1)], kernel, mode="valid")


def _compensated_filter(counts, sumw2, s):
    """Gaussian of ``s`` bins minus its mean over +-6 s, applied to the counts.

    Returns the output, its variance and its output for a peak of unit
    height at each bin. A constant background gives no output, and neither
    does a linear one. Near the ends the window shrinks evenly around the
    bin, to the bins that exist on both sides.
    """
    half = max(2, int(np.ceil(6 * s)))
    j = np.arange(-half, half + 1)
    gauss = np.exp(-0.5 * (j / s) ** 2)
    variance_counts = _filter(sumw2, _gaussian_kernel(s))   # smoother estimate of the variance
    n = counts.size
    response, variance, scale = np.empty(n), np.empty(n), np.empty(n)
    if n > 2 * half:
        kernel = gauss - gauss.mean()
        response[half:n - half] = np.correlate(counts, kernel, mode="valid")
        variance[half:n - half] = np.correlate(variance_counts, kernel**2, mode="valid")
        scale[half:n - half] = kernel @ gauss
        edges = list(range(half)) + list(range(n - half, n))
    else:
        edges = range(n)
    for i in edges:
        # A window shrunk evenly around the bin: still blind to a slope, and
        # it does not reach structures far away on the other side
        w = min(i, n - 1 - i, half)
        g = gauss[half - w:half + w + 1]
        kernel = g - g.mean()
        response[i] = kernel @ counts[i - w:i + w + 1]
        variance[i] = kernel**2 @ variance_counts[i - w:i + w + 1]
        scale[i] = kernel @ g
    return response, variance, scale


def snip(counts, iterations=20, *, smoothing=0.0):
    """Background of a spectrum with the SNIP algorithm, as an array.

    Each pass replaces a bin with the mean of its neighbours at distance p,
    when that is lower, for p = 1, 2, ..., ``iterations``: peaks narrower than
    the window are clipped away, while the background follows. The counts are
    compressed with log(log(sqrt(y + 1) + 1) + 1) first (Morháč et al., Nucl.
    Instrum. Meth. A 401 (1997) 113), so that small and large peaks are
    clipped alike. ``smoothing`` is the standard deviation, in bins, of a
    Gaussian smoothing applied before: without it the result follows the
    lower edge of the fluctuations and lies below the true background.
    """
    counts = np.asarray(counts, dtype=float)
    iterations = int(iterations)
    if iterations < 1:
        raise ValueError("iterations must be at least 1.")
    if smoothing < 0:
        raise ValueError("smoothing must not be negative.")
    if smoothing > 0:
        counts = _filter(counts, _gaussian_kernel(smoothing))
    v = np.log(np.log(np.sqrt(np.clip(counts, 0.0, None) + 1.0) + 1.0) + 1.0)
    for p in range(1, min(iterations, (v.size - 1) // 2) + 1):
        v[p:-p] = np.minimum(v[p:-p], 0.5 * (v[:-2 * p] + v[2 * p:]))
    return np.clip((np.exp(np.exp(v) - 1.0) - 1.0) ** 2 - 1.0, 0.0, None)


def _background_type(background):
    if background is None or isinstance(background, FunctionType):
        return background
    if background in _BACKGROUNDS:
        return _BACKGROUNDS[background]
    raise ValueError(
        f"background must be None, a FunctionType or one of {sorted(_BACKGROUNDS)}."
    )


# --- search --------------------------------------------------------------------

class PeakSearch:
    """Peaks found in a histogram by :meth:`Histogram1D.find_peaks`.

    The spectrum is filtered with a Gaussian of standard deviation ``sigma``
    minus its mean over +-6 sigma: the filter matches the shape of a peak and
    does not respond to a constant or linear background. The variance of its
    output follows from the counts, and a peak is a maximum of the output at
    least ``threshold`` standard deviations above zero. Maxima closer than 2
    sigma are one peak, the most significant, since two equal Gaussians that
    close have a single maximum. Peaks are not searched within 2 sigma of the
    ends of the histogram, where half of them would be outside.

    Attributes
    ----------
    positions : numpy.ndarray
        Positions of the peaks, in units of x, from left to right.
    heights : numpy.ndarray
        Estimated height of each peak above the background, in counts per bin.
    significances : numpy.ndarray
        Local significance of each peak, in standard deviations. With many
        bins some fluctuations pass by chance (the look-elsewhere effect).
    background : Histogram1D
        The background estimated with :func:`snip`.
    histogram, sigma, threshold
        What the search was given.
    """

    def __init__(self, histogram, sigma, *, threshold=4.0, iterations=None,
                 xmin=None, xmax=None):
        from .histogram import Histogram1D

        width = _bin_width(histogram)
        sigma = float(sigma)
        if not sigma > 0:
            raise ValueError("sigma must be positive.")
        s = sigma / width
        if s < 0.5:
            raise ValueError(
                f"sigma ({sigma:g}) is smaller than half a bin ({width:g}): peaks "
                "this narrow cannot be found; use smaller bins."
            )
        if iterations is None:
            iterations = int(np.ceil(4 * s))
        self.histogram = histogram
        self.sigma = sigma
        self.threshold = float(threshold)

        counts = histogram.counts
        self.background = Histogram1D(
            counts=snip(counts, iterations, smoothing=s), edges=histogram.edges.copy(),
            errors=np.zeros(histogram.n_bins),
        )

        response, variance, scale = _compensated_filter(counts, histogram.sumw2, s)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(variance > 0, response / np.sqrt(variance), 0.0)

        centers = histogram.centers
        low = -np.inf if xmin is None else float(xmin)
        high = np.inf if xmax is None else float(xmax)
        margin = int(np.ceil(2 * s))
        i = np.arange(max(1, margin), counts.size - max(1, margin))
        found = i[(response[i] > response[i - 1]) & (response[i] >= response[i + 1])
                  & (z[i] >= self.threshold) & (centers[i] >= low) & (centers[i] <= high)]
        # Two equal Gaussians closer than 2 sigma have a single maximum: closer
        # maxima come from the fluctuations on a broad structure, and only the
        # most significant is kept
        kept = []
        for k in found[np.argsort(-z[found], kind="stable")]:
            if all(abs(k - other) >= 2 * s for other in kept):
                kept.append(k)
        found = np.sort(np.array(kept, dtype=int))

        # Position from a parabola through the maximum, height from the
        # response of the filter to a Gaussian of this width
        left, middle, right = response[found - 1], response[found], response[found + 1]
        curvature = left - 2 * middle + right
        with np.errstate(invalid="ignore", divide="ignore"):
            shift = np.where(curvature < 0, 0.5 * (left - right) / curvature, 0.0)
        self.positions = centers[found] + np.clip(shift, -0.5, 0.5) * width
        self.heights = middle / scale[found]
        self.significances = z[found]

    @property
    def n_peaks(self):
        return int(self.positions.size)

    def __len__(self):
        return self.n_peaks

    def Fit(self, background="pol1", *, widths="common", xmin=None, xmax=None,
            method="auto"):
        """Fit Gaussian peaks at the positions found, plus a background.

        See :class:`PeakFit`; the starting values come from the search, and
        the fit is already run.
        """
        if not self.n_peaks:
            raise ValueError("No peaks were found: lower the threshold, or give "
                             "the positions to PeakFit.")
        fit = PeakFit(self.histogram, self.positions, self.sigma, background=background,
                      widths=widths, heights=self.heights, xmin=xmin, xmax=xmax,
                      method=method).run()
        # As Histogram1D.Fit: Draw shows the fitted curve over the histogram
        drawn = fit.function.copy()
        drawn.xmin, drawn.xmax = fit.range
        h = self.histogram
        h._fitted = (drawn, h.counts.copy(), h.edges.copy())
        return fit

    def report(self):
        lines = [
            f"Peak search: sigma = {self.sigma:g}, threshold = {self.threshold:g} "
            f"standard deviations, {self.n_peaks} peaks",
            "",
            f"{'#':>3}  {'Position':>12}  {'Height':>10}  {'Significance':>12}",
        ]
        for k, (x, height, z) in enumerate(
                zip(self.positions, self.heights, self.significances), start=1):
            lines.append(f"{k:>3}  {x:>12.6g}  {height:>10.4g}  {z:>12.1f}")
        return "\n".join(lines)

    def __repr__(self):
        return f"PeakSearch(n_peaks={self.n_peaks}, sigma={self.sigma:g})"


# --- fit -----------------------------------------------------------------------

class _PeaksModel:
    """Expected counts per bin: Gaussian peaks, given by their events, plus a background."""

    def __init__(self, n_peaks, widths, bin_width, background, center):
        self.n_peaks, self.widths, self.bin_width = n_peaks, widths, bin_width
        self.background, self.center = background, center
        self.n_width = {"free": n_peaks, "common": 1, "sqrt": 2}[widths]

    def sigmas(self, parameters, x):
        """Standard deviation of each peak, at its mean."""
        n = self.n_peaks
        means = np.asarray(parameters[n:2 * n], dtype=float)
        width = np.asarray(parameters[2 * n:2 * n + self.n_width], dtype=float)
        if self.widths == "free":
            return width
        if self.widths == "common":
            return np.full(n, width[0])
        return np.sqrt(np.clip(width[0] ** 2 + width[1] * means, 1e-300, None))

    def __call__(self, x, *parameters):
        x = np.asarray(x, dtype=float)
        n = self.n_peaks
        events = parameters[:n]
        means = parameters[n:2 * n]
        sigmas = self.sigmas(parameters, x)
        total = np.zeros_like(x)
        with np.errstate(all="ignore"):
            for N, mean, sigma in zip(events, means, sigmas):
                total = total + N * self.bin_width / (sigma * np.sqrt(2 * np.pi)) * np.exp(
                    -0.5 * ((x - mean) / sigma) ** 2)
        if self.background is not None:
            total = total + np.asarray(self.background(
                x - self.center, *parameters[2 * n + self.n_width:]), dtype=float)
        return total


class PeakFit(HistogramFit):
    """Fit of several Gaussian peaks plus a background to a histogram.

    Each peak is described by its number of events, so that the fit gives
    them directly, with errors and correlations; by its mean; and by its
    standard deviation. The fit uses the Poisson likelihood for unweighted
    histograms, as :meth:`Histogram1D.Fit`. As other fit classes, it is run
    with :meth:`run`: ``PeakFit(h, [400, 408], 3).run()``.
    :meth:`PeakSearch.Fit` does both steps.

    Parameters
    ----------
    histogram : Histogram1D
        With bins of equal width.
    positions : sequence of float
        Starting positions of the peaks, for example from
        :meth:`Histogram1D.find_peaks`, or given by hand to separate peaks
        that the search sees as one.
    sigma : float
        Starting standard deviation of the peaks, in units of x.
    background : {'pol1', 'pol0', 'pol2', 'pol3', 'expo'}, FunctionType or None
        Background under the peaks, as a function of x measured from the
        middle of the range of the fit, so that its parameters are not
        almost equivalent.
    widths : {'common', 'sqrt', 'free'}
        ``'common'``: one standard deviation for all peaks, as in a small
        part of a spectrum. ``'sqrt'``: sigma**2 = Sigma0**2 + K * mean, as in
        many detectors, where electronic noise and the statistics of the
        charge add up; the sign of Sigma0 has no meaning. ``'free'``: each
        peak has its own; for peaks that overlap the data rarely fix two
        widths, and the errors then do not cover the true values.
    heights : sequence of float, optional
        Starting heights above the background, in counts per bin.
    xmin, xmax : float, optional
        Range of the fit; by default the whole histogram. Peaks outside it
        are left out.
    method : {'auto', 'poisson', 'chi2'}
        As in :meth:`Histogram1D.Fit`.

    Attributes
    ----------
    positions, position_errors : numpy.ndarray
        Fitted means of the peaks.
    sigmas, sigma_errors : numpy.ndarray
        Standard deviations of the peaks.
    areas, area_errors : numpy.ndarray
        Events in each peak.
    """

    def __init__(self, histogram, positions, sigma, *, background="pol1", widths="common",
                 heights=None, xmin=None, xmax=None, method="auto"):
        if widths not in _WIDTHS:
            raise ValueError(f"widths must be one of {_WIDTHS}.")
        sigma = float(sigma)
        if not sigma > 0:
            raise ValueError("sigma must be positive.")
        bin_width = _bin_width(histogram)
        low = histogram.edges[0] if xmin is None else float(xmin)
        high = histogram.edges[-1] if xmax is None else float(xmax)
        positions = np.atleast_1d(np.asarray(positions, dtype=float))
        inside = (positions >= low) & (positions <= high)
        if not np.any(inside):
            raise ValueError("No peak positions lie in the range of the fit.")
        positions = positions[inside]
        n = positions.size
        if widths == "sqrt" and np.any(positions <= 0):
            raise ValueError("widths='sqrt' needs peaks at positive x.")

        background_type = _background_type(background)
        # The background is a function of x measured from the middle of the
        # range: far from x = 0 the parameters of a polynomial would be
        # almost equivalent, and their errors hard to compute
        center = 0.5 * (low + high)
        model = _PeaksModel(n, widths, bin_width,
                            None if background_type is None else background_type.model,
                            center)
        names = ([f"N{k}" for k in range(1, n + 1)] + [f"Mean{k}" for k in range(1, n + 1)])
        names += {"free": [f"Sigma{k}" for k in range(1, n + 1)], "common": ["Sigma"],
                  "sqrt": ["Sigma0", "K"]}[widths]
        if background_type is not None:
            names += list(background_type.parameter_names)
        function = Function1D(model, low, high, parameter_names=names, name="peaks")

        # Starting values: background from SNIP, peaks from the search
        centers = histogram.centers
        used = (centers >= low) & (centers <= high)
        s = sigma / bin_width
        estimate = snip(histogram.counts, int(np.ceil(4 * s)), smoothing=s)
        if heights is None:
            net = histogram.counts - estimate
            heights = np.interp(positions, centers, net)
        else:
            heights = np.atleast_1d(np.asarray(heights, dtype=float))[inside]
        events = np.clip(heights, 1.0, None) * sigma * np.sqrt(2 * np.pi) / bin_width
        start = list(events) + list(positions)
        if widths == "free":
            start += [sigma] * n
        elif widths == "common":
            start += [sigma]
        else:
            mean = float(np.mean(positions))
            start += [sigma / np.sqrt(2), 0.5 * sigma**2 / mean]
        if background_type is not None:
            guess = background_type(low - center, high - center)._starting_values(
                centers[used] - center, np.clip(estimate[used], 1e-3, None),
                histogram.widths[used])
            start += list(guess)

        for k in range(n):
            function.SetParLimits(f"N{k + 1}", 0.0, np.inf)
            function.SetParLimits(f"Mean{k + 1}", low, high)
        # Widths are positive. Sigma0 and K enter only through sigma**2, which
        # the model keeps positive: limits there would stop the errors when
        # one of them is near zero
        if widths != "sqrt":
            for name in names[2 * n:2 * n + model.n_width]:
                function.SetParLimits(name, 0.0, np.inf)
        if background_type is not None:
            for name, limits in background_type._limits.items():
                function.SetParLimits(name, *limits)

        self.n_peaks, self.widths, self._model = n, widths, model
        super().__init__(histogram, function, xmin=low, xmax=high,
                         p0=np.clip(start, *function.bounds), method=method)

    # --- results ----------------------------------------------------------

    def _covariance_of(self, indices):
        if self.covariance is None:
            return None
        return self.covariance[np.ix_(indices, indices)]

    @property
    def areas(self):
        return self.parameters[:self.n_peaks].copy()

    @property
    def area_errors(self):
        return None if self.errors is None else self.errors[:self.n_peaks].copy()

    @property
    def positions(self):
        return self.parameters[self.n_peaks:2 * self.n_peaks].copy()

    @property
    def position_errors(self):
        return None if self.errors is None else self.errors[self.n_peaks:2 * self.n_peaks].copy()

    @property
    def sigmas(self):
        return self._model.sigmas(self.parameters, None)

    @property
    def sigma_errors(self):
        if self.errors is None:
            return None
        n = self.n_peaks
        if self.widths == "free":
            return self.errors[2 * n:3 * n].copy()
        if self.widths == "common":
            return np.full(n, self.errors[2 * n])
        # Propagate Sigma0, K and the mean of each peak to its sigma
        sigma0, k = self.parameters[2 * n:2 * n + 2]
        result = []
        for i, (mean, sigma) in enumerate(zip(self.positions, self.sigmas)):
            indices = [2 * n, 2 * n + 1, n + i]
            gradient = np.array([sigma0, 0.5 * mean, 0.5 * k]) / sigma
            result.append(np.sqrt(gradient @ self._covariance_of(indices) @ gradient))
        return np.array(result)

    def peak(self, index):
        """Peak ``index`` (from 0) alone, as a :class:`Function1D` of the counts per bin.

        Its parameters are its events, mean and standard deviation. With
        common or ``'sqrt'`` widths the covariance is left out.
        """
        n = self.n_peaks
        if not 0 <= index < n:
            raise ValueError(f"Peak index {index} is out of range: there are {n} peaks.")
        width = self._model.bin_width

        def gaussian(x, N, Mean, Sigma):
            return N * width / (Sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - Mean) / Sigma) ** 2)

        part = Function1D(gaussian, *self.range,
                          [self.areas[index], self.positions[index], self.sigmas[index]],
                          name=f"peak{index + 1}")
        if self.widths == "free" and self.covariance is not None:
            part.covariance = self._covariance_of([index, n + index, 2 * n + index]).copy()
        return part

    def background_function(self):
        """The background alone, as a :class:`Function1D` of x, or None.

        Its parameters are those of the fit: they refer to x measured from
        the middle of the range.
        """
        if self._model.background is None:
            return None
        start = 2 * self.n_peaks + self._model.n_width
        names = self.parameter_names[start:]
        background, center = self._model.background, self._model.center

        def shifted(x, *parameters):
            return background(np.asarray(x, dtype=float) - center, *parameters)

        part = Function1D(shifted, *self.range, self.parameters[start:],
                          parameter_names=names, name="background")
        if self.covariance is not None:
            part.covariance = self._covariance_of(list(range(start, start + len(names)))).copy()
        return part

    def report(self):
        lines = [super().report(), "", "Peaks", "-" * 48,
                 f"{'#':>3}  {'Mean':>22}  {'Sigma':>22}  {'Events':>18}"]
        errors = (self.position_errors, self.sigma_errors, self.area_errors)
        for k in range(self.n_peaks):
            values = (self.positions[k], self.sigmas[k], self.areas[k])
            cells = [f"{v:.6g} ± {e[k]:.2g}" if e is not None else f"{v:.6g}"
                     for v, e in zip(values, errors)]
            lines.append(f"{k + 1:>3}  {cells[0]:>22}  {cells[1]:>22}  {cells[2]:>18}")
        return "\n".join(lines)


__all__ = ["PeakSearch", "PeakFit", "snip"]
