# Peaks

[Index](README.md)

In the spectra of a detector (gamma, alpha, mass spectra) the peaks sit on a slowly varying background. `physanalysis` takes three steps, as ROOT's `TSpectrum` does:

| Step | Method | In ROOT |
|---|---|---|
| estimate the background under the peaks | `h.background()` | `TSpectrum::Background` |
| find the peaks | `h.find_peaks(sigma)` | `TSpectrum::Search` |
| fit them all together, with the background | `peaks.Fit()` or `PeakFit` | `TSpectrumFit` |

All of them need bins of equal width. The [fifth notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/05_gamma_spectrum.ipynb) uses them on a complete gamma spectrum, up to the calibration and the recognition of a source.

## An example: a gamma spectrum

A falling background, the ¹³⁷Cs line at 662 keV and the two ⁶⁰Co lines at 1173 and 1332 keV. The resolution of the detector worsens with energy:

```python
import numpy as np
from physanalysis import Histogram1D

rng = np.random.default_rng(1)
resolution = lambda E: np.sqrt(1.0 + 0.004 * E)                 # sigma in keV
background = rng.exponential(400, 60000)
lines = [(662, 8000), (1173, 3000), (1332, 3000)]                # Cs-137 and Co-60
energies = np.concatenate([background] + [rng.normal(E, resolution(E), n) for E, n in lines])
h = Histogram1D(energies, bins=750, range=(0, 1500))             # 2 keV bins

peaks = h.find_peaks(sigma=2.5)             # expected width, in keV
print(peaks.report())                       # positions, heights, significances
fit = peaks.Fit("expo", widths="sqrt")      # three Gaussians plus an exponential background
print(fit.areas, fit.area_errors)           # events in each peak: about 8000, 3000, 3000
```

## The background

```python
estimate = h.background(iterations=20)          # a new Histogram1D
net = h - estimate                              # the peaks alone
```

- **Algorithm.** It is SNIP: each bin is replaced with the mean of its neighbours at distance p, when that is lower, for p from 1 to `iterations`. Peaks narrower than the window disappear, the background stays.
- **`iterations`.** It must exceed the width of the peaks in bins, about 4 sigma. With values too large the background stops following the curves of the spectrum.
- **`smoothing`.** Before SNIP the spectrum is smoothed with a Gaussian `smoothing` bins wide, by default `iterations / 4`. **Without smoothing**, as in ROOT, the background follows the lower edge of the fluctuations and comes out systematically low. `smoothing=0` gives the original algorithm.

The function `snip(counts, iterations)` does the same on an array.

## The search

```python
peaks = h.find_peaks(sigma=2.5, threshold=4, xmin=500)
peaks.positions                    # positions, from left to right
peaks.heights                      # heights above the background, in counts per bin
peaks.significances                # how many standard deviations above the fluctuations
peaks.background                   # the background estimated with SNIP
```

The result is a `PeakSearch`; `peaks.n_peaks`, or `len(peaks)`, is the number of peaks found.

- **The filter.** The spectrum is compared with a Gaussian `sigma` wide, minus its mean over ±6 sigma: it responds to peaks of that width and not to a constant or linear background, not even at the ends of the spectrum.
- **The threshold is statistical.** The variance of the output of the filter follows from the counts, and a peak is accepted when it exceeds `threshold` standard deviations. In ROOT the threshold is instead a fraction of the highest peak: a small but significant peak next to a large one is lost.
- **`threshold`.** With 4 (the default), on a spectrum of 1000 bins of background alone, about one false peak turns up every hundred spectra; with 3, one every two. The significance is *local*: the more bins you look at, the more fluctuations pass the threshold by chance.
- **`sigma`.** It is the expected width, in units of x. Peaks narrower than half a bin cannot be found.
- **Close peaks.** Two peaks less than 3-4 sigma apart may be seen as one. The fit separates them, when given both positions. Maxima closer than 2 sigma always count as one peak, the most significant: two equal Gaussians that close have a single maximum, and the extra maxima come from the fluctuations on a broad structure.
- **Ends.** Peaks are not searched within 2 sigma of the ends of the histogram: half of the peak would be outside.

## The fit

```python
from physanalysis import PeakFit

fit = peaks.Fit("pol1")                                  # from the positions found
fit = PeakFit(h, [1173, 1332], 2.5, xmin=1100, xmax=1400).run()   # positions given by hand

fit.areas, fit.area_errors             # events in each peak
fit.positions, fit.position_errors     # means
fit.sigmas, fit.sigma_errors           # widths
fit.peak(0)                            # the first peak alone, as a Function1D
fit.background_function()              # the background alone
print(fit.report())                    # parameters, correlations and table of the peaks
```

- **The model.** It is a sum of Gaussians, each described by its number of events `N1`, `N2`…, its mean `Mean1`… and its width, plus a background. The fit therefore gives directly the events of each peak, with errors and correlations.
- **The method.** As `h.Fit`, it uses the Poisson likelihood for unweighted histograms.
- **The background.** `"pol0"`, `"pol1"` (default), `"pol2"`, `"pol3"`, `"expo"`, `"expo_pol2"` and `"expo_pol3"` (exponential of a polynomial, always positive), a ready-made function such as `pol2`, or `None`. It is a function of x measured from the middle of the range of the fit: far from x = 0 the parameters of a polynomial would be almost equivalent, and their errors hard to compute.
- **Starting values** come from the search, or from the positions given and from SNIP.
- **Widths.**

| `widths` | Width | When |
|---|---|---|
| `"common"` (default) | one for all peaks | a narrow part of the spectrum |
| `"sqrt"` | sigma² = Sigma0² + K · mean | a wide spectrum: electronic noise plus statistics of the charge |
| `"free"` | one per peak | well separated peaks |

With overlapping peaks and free widths the data rarely fix two widths: the fit widens one peak and narrows the other, and the errors no longer cover the true values. The tests check this with toy Monte Carlo: with `"common"` and `"sqrt"` the events found scatter around the true ones as their errors say.

## Peaks with tails and resonances

Not all peaks are Gaussian. `shape` chooses the shape, the same for all the peaks of the fit:

| `shape` | Peak | Parameters, besides events and mean |
|---|---|---|
| `"gaus"` (default) | resolution only | `Sigma` |
| `"crystal_ball"` | Gaussian with a tail, for example from lost energy | `Sigma`, `Alpha`, `Power` |
| `"breit_wigner"` | resonance, with negligible resolution | `Gamma1`, `Gamma2`… |
| `"relativistic_breit_wigner"` | the same, with the relativistic formula: x is a mass | `Gamma1`, `Gamma2`… |
| `"voigt"` | resonance broadened by the resolution | `Sigma`, `Gamma1`, `Gamma2`… |

```python
from physanalysis import crystal_ball

rng = np.random.default_rng(3)
lines_with_tail = [crystal_ball(50, 150, [1, m, 2, 1.2, 3]).GetRandom(6000, rng=rng) for m in (90, 115)]
h = Histogram1D(np.concatenate(lines_with_tail + [rng.uniform(50, 150, 5000)]),
                bins=200, range=(50, 150))
fit = PeakFit(h, [90, 115], 2, shape="crystal_ball", fixed={"Power": 3}).run()
print(fit.report())

x = np.concatenate([91.2 + 1.25 * rng.standard_cauchy(8000),               # width 2.5
                    rng.uniform(70, 110, 4000)]) + rng.normal(0, 1.0, 12000)   # resolution 1
resonance = Histogram1D(x, bins=160, range=(70, 110))
fit = PeakFit(resonance, [91], 2, shape="voigt", fixed={"Sigma": 1.0}).run()
print(fit.gammas, fit.gamma_errors)
```

- **The tail** of the Crystal Ball starts `Alpha` sigma from the mean and falls as a power with exponent `Power`. It is on the left; to have it on the right, start from a negative value: `start={"Alpha": -1.5}`.
- **`fixed` and `start`** fix a parameter or change its starting value, by name. The data are often not enough to determine `Alpha`, `Power` and the background together: if the shape of the tail is known from a simulation or a calibration, it is better to fix it.
- **Voigt.** `Sigma` and `Gamma` broaden the peak in a similar way. If the resolution is known, fix it: `Gamma` will be much more precise. `Gamma` is the full width at half maximum of the resonance.
- **The events** are those of the whole peak, including the tails outside the range of the fit, which for these shapes can be several percent. Those in the range are `fit.peak(0).Integral() / bin_width`.
- **The widths.** `widths` refers to `Sigma`, and to `Gamma` with the two Breit-Wigner shapes, where the default is `"free"`.
- **What is missing.** The resonances add up without interference and have a constant width, which does not depend on the mass: ρ and ω together, or the exact shape of the ρ, need a dedicated model with `h.Fit`. The relativistic shape does not include the resolution.

### Broad resonances over a curved background

For a narrow resonance the two Breit-Wigner shapes coincide. If `Gamma` is not small compared with the mass, the relativistic one is needed:

```python
from physanalysis import expo_pol, relativistic_breit_wigner

background = expo_pol(2)(0.4, 1.6, [3, 5.6, -2.5]).GetRandom(70000, rng=rng)
rho = relativistic_breit_wigner(0.4, 1.6, [1, 0.775, 0.149]).GetRandom(20000, rng=rng)
spectrum = Histogram1D(np.concatenate([background, rho]), bins=240, range=(0.4, 1.6))  # GeV

fit = PeakFit(spectrum, [0.77], 0.05, shape="relativistic_breit_wigner", background="expo_pol2").run()
print(fit.positions, fit.gammas)
```

- **The difference matters.** In simulated spectra with two relativistic resonances (0.775 and 1.275 GeV), the non-relativistic formula shifts the first mass by 2 MeV, more than one standard deviation, and overestimates the events of the second by 10%. The χ² stays good: **the fit does not warn of the mistake**.
- **The background matters even more.** With a simple `"expo"` instead of `"expo_pol2"` the broad resonances absorb the curvature of the background, and the events are completely wrong. Here the p-value of the fit is almost zero: always check it, and try one more degree.

## Drawing

```python
from physcanvas import Canvas, VLine

with Canvas() as c:
    h.Draw("E", label="data")                           # with the fit of the peaks
    peaks.background.Draw("same", label="SNIP background")
    for x in peaks.positions:
        c.draw(VLine(x).line_style(":"))
    c.x_range(1100, 1400)
    c.legend()
```
