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
from scipy.special import erf, voigt_profile

from .function import (
    Function1D, FunctionType, _crystal_ball, expo, expo_pol, pol0, pol1, pol2, pol3,
)
from .histogram_fit import HistogramFit

_BACKGROUNDS = {"pol0": pol0, "pol1": pol1, "pol2": pol2, "pol3": pol3, "expo": expo,
                "expo_pol2": expo_pol(2), "expo_pol3": expo_pol(3)}
_WIDTHS = ("free", "common", "sqrt")
_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))  # of a Gaussian, in standard deviations


# --- shapes: densities of area 1 -------------------------------------------------

def _gaussian_density(x, mean, sigma):
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def _crystal_ball_density(x, mean, sigma, alpha, power):
    """Tail on the left for positive ``alpha``, on the right for negative."""
    a = abs(alpha)
    area = sigma * (power / (a * (power - 1.0)) * np.exp(-0.5 * a**2)
                    + np.sqrt(0.5 * np.pi) * (1.0 + erf(a / np.sqrt(2.0))))
    distance = np.copysign(1.0, alpha) * (x - mean)
    return _crystal_ball(distance, 1.0, 0.0, sigma, a, power) / area


def _breit_wigner_density(x, mean, gamma):
    return 0.5 * gamma / np.pi / ((x - mean) ** 2 + 0.25 * gamma**2)


def _relativistic_density(x, mean, gamma):
    """Area 1 for x from 0 to infinity."""
    x = np.asarray(x, dtype=float)
    root = mean * np.hypot(mean, gamma)
    area = np.pi * np.sqrt(0.5 * (mean**2 + root)) / (2.0 * mean * gamma * root)
    return np.where(x > 0, 1.0 / ((x**2 - mean**2) ** 2 + (mean * gamma) ** 2), 0.0) / area


def _voigt_density(x, mean, sigma, gamma):
    return voigt_profile(x - mean, abs(sigma), 0.5 * abs(gamma))


_SHAPES = {"gaus": _gaussian_density, "crystal_ball": _crystal_ball_density,
           "breit_wigner": _breit_wigner_density,
           "relativistic_breit_wigner": _relativistic_density, "voigt": _voigt_density}
_RESONANCES = ("breit_wigner", "relativistic_breit_wigner")  # without resolution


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

    def Fit(self, background="pol1", *, widths=None, xmin=None, xmax=None,
            method="auto", shape="gaus", start=None, fixed=None):
        """Fit peaks at the positions found, plus a background.

        See :class:`PeakFit`; the starting values come from the search, and
        the fit is already run.
        """
        if not self.n_peaks:
            raise ValueError("No peaks were found: lower the threshold, or give "
                             "the positions to PeakFit.")
        fit = PeakFit(self.histogram, self.positions, self.sigma, background=background,
                      widths=widths, heights=self.heights, xmin=xmin, xmax=xmax,
                      method=method, shape=shape, start=start, fixed=fixed).run()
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
    """Expected counts per bin: peaks, given by their events, plus a background.

    Parameters: events, means, widths, other parameters of the shape, background.
    """

    def __init__(self, n_peaks, shape, widths, bin_width, background, center):
        self.n_peaks, self.shape, self.widths = n_peaks, shape, widths
        self.bin_width, self.background, self.center = bin_width, background, center
        self.density = _SHAPES[shape]
        self.n_width = {"free": n_peaks, "common": 1, "sqrt": 2}[widths]
        self.n_extra = {"crystal_ball": 2, "voigt": n_peaks}.get(shape, 0)
        self.n_signal = 2 * n_peaks + self.n_width + self.n_extra

    def peak_widths(self, parameters):
        """Sigma of each peak at its mean, or Gamma for the resonances."""
        n = self.n_peaks
        means = np.asarray(parameters[n:2 * n], dtype=float)
        width = np.asarray(parameters[2 * n:2 * n + self.n_width], dtype=float)
        if self.widths == "free":
            return width
        if self.widths == "common":
            return np.full(n, width[0])
        return np.sqrt(np.clip(width[0] ** 2 + width[1] * means, 1e-300, None))

    def shape_parameters(self, parameters):
        """For each peak, what its density needs after x."""
        n = self.n_peaks
        extra = parameters[2 * n + self.n_width:self.n_signal]
        for k, width in enumerate(self.peak_widths(parameters)):
            own = extra[k:k + 1] if self.shape == "voigt" else extra
            yield (parameters[n + k], width, *own)

    def __call__(self, x, *parameters):
        x = np.asarray(x, dtype=float)
        total = np.zeros_like(x)
        with np.errstate(all="ignore"):
            for N, own in zip(parameters, self.shape_parameters(parameters)):
                total = total + N * self.bin_width * self.density(x, *own)
        if self.background is not None:
            total = total + np.asarray(self.background(
                x - self.center, *parameters[self.n_signal:]), dtype=float)
        return total


class PeakFit(HistogramFit):
    """Fit of several peaks plus a background to a histogram.

    Each peak is described by its number of events, so that the fit gives
    them directly, with errors and correlations; by its mean; and by its
    width. The fit uses the Poisson likelihood for unweighted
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
    background : str, FunctionType or None
        ``'pol0'`` to ``'pol3'``, ``'expo'``, or ``'expo_pol2'`` and
        ``'expo_pol3'``, the exponential of a polynomial, which is always
        positive; for other degrees use ``expo_pol(degree)``.
        Background under the peaks, as a function of x measured from the
        middle of the range of the fit, so that its parameters are not
        almost equivalent.
    shape : str
        Shape of all the peaks. ``'gaus'``, the default.
        ``'crystal_ball'``: a Gaussian with a
        power-law tail, for example from lost energy, which starts ``Alpha``
        standard deviations from the mean and falls with exponent ``Power``,
        both common to all peaks. The tail is on the left; with a negative
        starting ``Alpha`` it is on the right. ``'breit_wigner'``: a
        non-relativistic resonance of full width ``Gamma``, with negligible
        resolution. ``'relativistic_breit_wigner'``: the same with the
        relativistic formula in the mass x, for resonances whose width is
        not small compared with their mass; the width does not depend on
        the mass. ``'voigt'``: a non-relativistic resonance seen with a Gaussian resolution
        ``Sigma``; each peak has its own ``Gamma1``, ``Gamma2``...
    widths : {'common', 'sqrt', 'free'}, optional
        By default ``'free'`` for the Breit-Wigner shapes, where it refers
        to ``Gamma``, and ``'common'`` for the other shapes, where it refers to
        ``Sigma``.
        ``'common'``: one standard deviation for all peaks, as in a small
        part of a spectrum. ``'sqrt'``: sigma**2 = Sigma0**2 + K * mean, as in
        many detectors, where electronic noise and the statistics of the
        charge add up; the sign of Sigma0 has no meaning. ``'free'``: each
        peak has its own; for peaks that overlap the data rarely fix two
        widths, and the errors then do not cover the true values.
    heights : sequence of float, optional
        Starting heights above the background, in counts per bin.
    start, fixed : dict, optional
        Starting values, and values kept constant, by parameter name. For
        example ``fixed={"Power": 3}`` when the data do not determine the
        tail, or ``fixed={"Sigma": 1.2}`` for a known resolution.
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
        Standard deviations of the peaks; None for the Breit-Wigner shapes.
    gammas, gamma_errors : numpy.ndarray
        Full widths of the resonances; None for the shapes without them.
    areas, area_errors : numpy.ndarray
        Events in each peak, including the tails outside the range of the
        fit. Those in the range are ``fit.peak(k).Integral()`` divided by
        the width of the bins.
    """

    def __init__(self, histogram, positions, sigma, *, background="pol1", widths=None,
                 heights=None, xmin=None, xmax=None, method="auto", shape="gaus",
                 start=None, fixed=None):
        if shape not in _SHAPES:
            raise ValueError(f"shape must be one of {tuple(_SHAPES)}.")
        if widths is None:
            widths = "free" if shape in _RESONANCES else "common"
        if widths not in _WIDTHS:
            raise ValueError(f"widths must be one of {_WIDTHS}.")
        if widths == "sqrt" and shape in _RESONANCES:
            raise ValueError("widths='sqrt' describes a resolution: with a resonance "
                             "use shape='voigt'.")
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
        if shape == "relativistic_breit_wigner" and np.any(positions <= 0):
            raise ValueError("A relativistic Breit-Wigner needs x to be a mass: peaks at positive x.")

        background_type = _background_type(background)
        # The background is a function of x measured from the middle of the
        # range: far from x = 0 the parameters of a polynomial would be
        # almost equivalent, and their errors hard to compute
        center = 0.5 * (low + high)
        model = _PeaksModel(n, shape, widths, bin_width,
                            None if background_type is None else background_type.model,
                            center)
        names = ([f"N{k}" for k in range(1, n + 1)] + [f"Mean{k}" for k in range(1, n + 1)])
        width_name = "Gamma" if shape in _RESONANCES else "Sigma"
        names += {"free": [f"{width_name}{k}" for k in range(1, n + 1)],
                  "common": [width_name], "sqrt": ["Sigma0", "K"]}[widths]
        if shape == "crystal_ball":
            names += ["Alpha", "Power"]
        elif shape == "voigt":
            names += [f"Gamma{k}" for k in range(1, n + 1)]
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
        # ``sigma`` describes the observed width, whatever the shape
        width = {"voigt": 0.7 * sigma}.get(shape, _FWHM * sigma if shape in _RESONANCES else sigma)
        extra = {"crystal_ball": [1.5, 3.0], "voigt": [sigma] * n}.get(shape, [])
        top = np.array([model.density(m, m, width, *extra[:1 if shape == "voigt" else None])
                        for m in positions])
        values = list(np.clip(heights, 1.0, None) / (top * bin_width)) + list(positions)
        if widths == "free":
            values += [width] * n
        elif widths == "common":
            values += [width]
        else:
            values += [width / np.sqrt(2), 0.5 * width**2 / float(np.mean(positions))]
        values += extra
        if background_type is not None:
            guess = background_type(low - center, high - center)._starting_values(
                centers[used] - center, np.clip(estimate[used], 1e-3, None),
                histogram.widths[used])
            values += list(guess)
        start, fixed = dict(start or {}), dict(fixed or {})
        for name, value in {**start, **fixed}.items():
            values[function._index(name)] = float(value)

        for k in range(n):
            function.SetParLimits(f"N{k + 1}", 0.0, np.inf)
            function.SetParLimits(f"Mean{k + 1}", low, high)
        # Widths are positive. Sigma0 and K enter only through sigma**2, which
        # the model keeps positive: limits there would stop the errors when
        # one of them is near zero
        if widths != "sqrt":
            for name in names[2 * n:2 * n + model.n_width]:
                function.SetParLimits(name, 0.0, np.inf)
        if shape == "voigt":
            for name in names[2 * n + model.n_width:model.n_signal]:
                function.SetParLimits(name, 0.0, np.inf)
        elif shape == "crystal_ball":
            # Below 1 the tail contains an infinite number of events
            function.SetParLimits("Power", 1.05, 200.0)
            right = values[names.index("Alpha")] < 0
            function.SetParLimits("Alpha", *((-20.0, -0.05) if right else (0.05, 20.0)))
        if background_type is not None:
            for name, limits in background_type._limits.items():
                function.SetParLimits(name, *limits)
        for name, limits in zip(names, np.transpose(function.bounds)):
            if name in {**start, **fixed} and not limits[0] <= values[names.index(name)] <= limits[1]:
                raise ValueError(f"The value of {name} ({values[names.index(name)]:g}) is outside "
                                 f"its limits [{limits[0]:g}, {limits[1]:g}].")
        for name, value in fixed.items():
            function.FixParameter(name, float(value))

        self.n_peaks, self.shape, self.widths, self._model = n, shape, widths, model
        super().__init__(histogram, function, xmin=low, xmax=high,
                         p0=np.clip(values, *function.bounds), method=method)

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
        return None if self.shape in _RESONANCES else self._model.peak_widths(self.parameters)

    @property
    def sigma_errors(self):
        return None if self.shape in _RESONANCES else self._width_errors()

    @property
    def gammas(self):
        if self.shape in _RESONANCES:
            return self._model.peak_widths(self.parameters)
        if self.shape == "voigt":
            return self.parameters[self._model.n_signal - self.n_peaks:self._model.n_signal].copy()
        return None

    @property
    def gamma_errors(self):
        if self.shape in _RESONANCES:
            return self._width_errors()
        if self.shape == "voigt" and self.errors is not None:
            return self.errors[self._model.n_signal - self.n_peaks:self._model.n_signal].copy()
        return None

    def _width_errors(self):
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

        Its parameters are its events, its mean and those of its shape. The
        covariance is left out if some of them are common to all peaks.
        """
        n, model = self.n_peaks, self._model
        if not 0 <= index < n:
            raise ValueError(f"Peak index {index} is out of range: there are {n} peaks.")
        names = {"gaus": ["Sigma"], "crystal_ball": ["Sigma", "Alpha", "Power"],
                 "breit_wigner": ["Gamma"],
                 "relativistic_breit_wigner": ["Gamma"], "voigt": ["Sigma", "Gamma"]}[self.shape]

        def single(x, N, *own):
            with np.errstate(all="ignore"):
                return N * model.bin_width * model.density(np.asarray(x, dtype=float), *own)

        own = list(model.shape_parameters(self.parameters))[index]
        part = Function1D(single, *self.range, [self.areas[index], *own],
                          parameter_names=["N", "Mean", *names], name=f"peak{index + 1}")
        if self.widths == "free" and self.shape != "crystal_ball" and self.covariance is not None:
            indices = [index, n + index, 2 * n + index]
            if self.shape == "voigt":
                indices.append(3 * n + index)
            part.covariance = self._covariance_of(indices).copy()
        return part

    def background_function(self):
        """The background alone, as a :class:`Function1D` of x, or None.

        Its parameters are those of the fit: they refer to x measured from
        the middle of the range.
        """
        if self._model.background is None:
            return None
        start = self._model.n_signal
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
        columns = [("Mean", self.positions, self.position_errors, 22),
                   ("Sigma", self.sigmas, self.sigma_errors, 22),
                   ("Gamma", self.gammas, self.gamma_errors, 22),
                   ("Events", self.areas, self.area_errors, 18)]
        columns = [c for c in columns if c[1] is not None]
        lines = [super().report(), "", "Peaks", "-" * 48,
                 f"{'#':>3}" + "".join(f"  {name:>{width}}" for name, _, _, width in columns)]
        for k in range(self.n_peaks):
            line = f"{k + 1:>3}"
            for _, values, errors, width in columns:
                cell = f"{values[k]:.6g}" + ("" if errors is None else f" ± {errors[k]:.2g}")
                line += f"  {cell:>{width}}"
            lines.append(line)
        return "\n".join(lines)


__all__ = ["PeakSearch", "PeakFit", "snip"]
