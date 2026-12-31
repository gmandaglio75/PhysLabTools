# Statistics

[Index](README.md)

## Intervals for counts and fractions

```python
from physanalysis import binomial_interval, poisson_interval

low, high = poisson_interval(5)                          # Poisson mean, with 5 events
low, high = binomial_interval(70, 100, method="wilson")
```

Both accept `confidence_level` (1σ by default) and arrays. The binomial methods are `"wilson"`, `"clopper-pearson"` and `"jeffreys"`.

## Feldman-Cousins limits

Interval on the number of signal events, with a known background. It switches by itself from an interval to an upper limit and never gives negative values.

```python
from physanalysis import feldman_cousins

low, high = feldman_cousins(4, 3.0, confidence_level=0.90)       # observed, expected background
```

- If `low` is 0, the signal was not observed and `high` is the upper limit.
- It reproduces the tables of the original paper (Phys. Rev. D 57, 3873).
- The background is assumed to be known **exactly**: its uncertainty is not included. For an upper limit that takes it into account, use the [CLs method](#limits-with-the-cls-method).

## Background from the sidebands

In the search for a narrow peak, the background can be estimated from the data. For each bin of the spectrum, the bins around it are excluded, a Chebyshev polynomial is fitted to those on both sides and interpolated in the middle. It is the method of the KLOE search for the U boson. A histogram and the resolution are enough:

```python
import numpy as np
from scipy.stats import norm
from physanalysis import Histogram1D, SidebandFit, cls_limit, sideband_scan

rng = np.random.default_rng(4)
edges = np.linspace(0.52, 0.98, 231)                     # 2 MeV
x = 0.5 * (edges[1:] + edges[:-1])
h = Histogram1D(counts=rng.poisson(1300 - 900 * (x - 0.75)), edges=edges)

scan = sideband_scan(h, resolution=0.002)
print(scan.report())
scan.Draw(label="data")
background = scan.background             # a histogram, with its errors
scan.save("sidebands.txt")
```

`resolution` is the standard deviation of the signal. If it changes along the spectrum, give a function. For example, in a spectrum of squared mass:

```python
def resolution(m2):                      # m = sqrt(m2), known within 5 MeV
    return max(0.0005, 2 * np.sqrt(max(m2, 0)) * 0.005)

m2 = Histogram1D(rng.normal(0.1, 0.06, 200000), bins=120, range=(-0.05, 0.25))
scan = sideband_scan(m2, resolution, inner=3, outer=12)
```

The options, the same for `sideband_scan` and `SidebandFit`:

| Option | Meaning |
|---|---|
| `resolution` | σ of the signal, a number or a function; without it, the width of the bins |
| `inner=3` | σ excluded on each side: every bin touched by this interval stays out of the fit |
| `outer=15` | σ on each side where the sidebands end |
| `min_bins=9` | with a `resolution`, minimum number of bins of each sideband |
| `degree=(1, 2, 3, 4, 5)` | degrees to try, or a single one |
| `selection` | `"likelihood-ratio"`: the lowest degree that the others do not improve; `"chi2"`: χ²/ndf closest to 1, as in the KLOE analysis |
| `method` | `"poisson"`, `"chi2"` or `"auto"`, as in `h.Fit` |
| `shape` | known function that multiplies the polynomial, for example the ρ-ω interference |
| `xmin`, `xmax` | limits of the bins used |
| `one_sided` | accept the ends of the spectrum, with one sideband only: `True` for the scan |
| `centers` | only for the scan: positions to study, instead of all the bins |

The result of the scan is a `SidebandScan`, with one value per position: `center`, `n_background`, `error`, `n_observed`, `significance`, `degree`, `p_value`, `one_sided`... `scan.fits` contains the single `SidebandFit` objects. Nearby positions share most of their data and are not independent.

At the ends, where there is only one sideband (outside the dashed lines of `Draw`), the polynomial is extrapolated, with degree 3 at most, and the errors are much larger.

### A single position

```python
side = SidebandFit(h, 0.701, resolution=0.002)
print(side.report())
side.Draw()

expected = np.diff(norm.cdf(side.data.edges, 0.701, 0.002))  # one signal event
limit = cls_limit(side.data, side.background, Histogram1D(counts=expected, edges=side.data.edges),
                  background_error=side.relative_error)
```

- `n_background` is the background in the whole window. `stat_error` comes from the fluctuations of the sidebands, `model_error` is the change with a polynomial of two more degrees, `error` combines them and `relative_error` is the value for `cls_limit`.
- The bins of `background` are strongly correlated, because they come from the same curve: adding their errors in quadrature underestimates the total. Use `error`, or `covariance`.
- `candidates` contains the results of all the degrees tried, and `confidence_band(level=0.95)` the curve with its band.

**All errors are at 1σ**, while ROOT's `GetConfidenceIntervals` gives 95% unless asked otherwise.

The method requires a signal much narrower than the sidebands: a broad one is absorbed by the polynomial. If the polynomial does not describe the sidebands a warning suggests what to change. In simulated spectra of several shapes the errors contained the true value in 63-75% of the cases, and in about 90% with one sideband. These are averages: where the curvature changes quickly it can be less, so check with simulated spectra similar to yours.

### Limits along the whole spectrum

`sideband_limits` repeats the scan and, at each position, computes the CLs upper limit on the number of signal events and the p-value of the background alone:

```python
from physanalysis import sideband_limits

search = sideband_limits(h, resolution=0.002, variations=True)
print(search.report())
search.Draw()                            # observed and expected limits, 1 and 2σ bands
search.Draw("P")                         # local p-values
search.save("limits.txt")

print(search.global_p_value(20, rng=1).report())         # better at least 200 spectra
```

| Option | Meaning |
|---|---|
| `signal` | function `signal(edges, center)`: events expected in each bin for one produced event; without it, a Gaussian |
| `variations` | other settings of the fit, for the systematic error: `True` for a standard list, or for example `[{"outer": 10}, {"degree": 4}]` |
| `confidence_level=0.9` | confidence level of the limits |
| `calculation` | `"exact"` uses `cls_limit`; `"gaussian"` is a fast approximation for many events; `"auto"` chooses it if every window has at least 5000 background events |
| `one_sided=False` | without `centers`, study only the positions with complete sidebands |

The other options are those of `SidebandFit`. In a spectrum of squared mass the signal is not a Gaussian, and its shape must be given:

```python
def signal(edges, m2):                   # Gaussian in m, 5 MeV wide
    m = np.sqrt(np.clip(edges, 0, None))
    return np.diff(norm.cdf(m, np.sqrt(max(m2, 1e-6)), 0.005))

centers = m2.centers[(m2.centers > 0.05) & (m2.centers < 0.1)]
search = sideband_limits(m2, resolution, centers, signal=signal, outer=12)
height = search.histogram("observed", per_bin=True)
```

The result is a `SidebandLimits`, with one value per position:

- `observed`, `expected`, `band_1sigma` and `band_2sigma` are the limits, in total events. With `per_bin=True`, or `Draw("B")`, you get the number of events in the central bin, to be compared with the data. Each bin is a separate hypothesis: do not add them.
- `n_signal` and `error` are the signal events that best describe the excess; `p_value` and `significance` tell how unlikely it is with the background alone.
- `background_error` is the relative error on the background: `fit_error`, averaged within ±1σ because it changes at random between nearby positions, and `systematic`, the root mean square of the variations. The variations use partly different data, so they also contain statistical fluctuations: the systematic error is conservative.
- `global_p_value` takes into account all the positions studied, with simulated spectra, and returns a `GlobalPValue`. A small local p-value is not enough by itself. `width` is the width of the significance in the simulated spectra: below 1 the results are conservative, above 1 optimistic.

The [ninth notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/09_sideband_background.ipynb) shows a complete analysis, and what happens when the resolution is too broad.

## Limits with the CLs method

Upper limit on a signal of known shape, for example a peak hidden in a spectrum. It uses the whole histogram, like ROOT's `TLimit`.

```python
import numpy as np
from physanalysis import Histogram1D, cls_limit, cls_test

rng = np.random.default_rng(1)
edges = np.linspace(0, 10, 21)
centers = 0.5 * (edges[1:] + edges[:-1])
peak = np.exp(-0.5 * ((centers - 5) / 0.7) ** 2)

background = Histogram1D(counts=np.full(20, 8.0), edges=edges)       # expected events
signal = Histogram1D(counts=peak / peak.sum(), edges=edges)          # area 1
data = Histogram1D(counts=rng.poisson(8.0, 20), edges=edges)

limit = cls_limit(data, background, signal, confidence_level=0.90)
print(limit.report())
limit.observed                           # maximum number of signal events
limit.expected, limit.band_1sigma, limit.band_2sigma
```

- The limit is the factor by which `signal` must be multiplied. If `signal` has area 1, it is a number of events.
- `expected` is the median limit that would be obtained without signal; the two bands contain 68% and 95% of the experiments.
- `background_error=0.02` and `signal_error=0.05` add relative uncertainties on the normalizations, here 2% and 5%. Uncertainties on the *shape* are not included.
- With `None` instead of the data only the expected limit is computed.
- Arrays can be given instead of histograms or, for a single count, numbers: `cls_limit(6, 7.4, 1)`.

To test a specific signal, predicted by a theory:

```python
test = cls_test(data, background, signal.scale(30))
test.CLs, test.CLb, test.CLsb            # excluded at 90% if CLs < 0.1
```

The results are of type `CLsLimit` and `CLsResult`. The probabilities are computed without simulations, so they do not fluctuate from one call to the next. The [third notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/03_u_boson_limit.ipynb) shows a complete analysis.

| | Feldman-Cousins | CLs |
|---|---|---|
| Data | one count | one count or a histogram |
| Result | interval or limit | only an upper limit |
| Coverage | as stated, or slightly more | higher than stated, for caution |
| Uncertainties | not included | on the normalizations |

## Intervals from the likelihood

With few data the errors are not symmetric. The profile likelihood computes them from the real shape of the curve:

```python
import numpy as np
from physanalysis import Histogram1D, expo, gaus, profile_interval_from_fit

rng = np.random.default_rng(3)
h = Histogram1D(rng.normal(5, 1, 60), bins=20, range=(0, 10))
fit = h.Fit(gaus)
low, high = profile_interval_from_fit(fit, parameter=1)          # 1 = Mean
```

It works with `h.Fit`, `Fit` and `UnbinnedFit`. For a −ln L function of your own:

```python
from physanalysis import delta_nll_scan, profile_likelihood_interval

measurements = rng.normal(10, 2, 50)

def nll(p):
    mu, sigma = p
    return np.sum(0.5 * ((measurements - mu) / sigma) ** 2) + measurements.size * np.log(sigma)

minimum = [measurements.mean(), measurements.std()]
low, high = profile_likelihood_interval(nll, minimum, 0, bounds=[(None, None), (0.1, None)])
values, delta = delta_nll_scan(nll, minimum, 0, bounds=[(None, None), (0.1, None)])
```

`delta` is Δ(−ln L): 1σ corresponds to 0.5. The starting point must be the minimum.

## Comparing two hypotheses

The likelihood ratio test compares a simple model with one that contains it:

```python
from physanalysis import likelihood_ratio_test

data = np.concatenate([rng.normal(5, 0.3, 60), 10 * rng.random(500)])
h = Histogram1D(data, bins=50, range=(0, 10))

model = (gaus + expo)(0, 10)
model.FixParameter("gaus_Mean", 5).FixParameter("gaus_Sigma", 0.3)
background_only = h.Fit(expo)
full = h.Fit(model, p0=[5, 5, 0.3, *background_only.parameters])

q, p = likelihood_ratio_test(full.nll, background_only.nll, n_extra_params=1)
```

If the position and width of the signal are fixed in advance, the significance is about √q. If you search for the best peak instead, it must be corrected: see the [second notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/02_signal_and_background.ipynb).

## Toy Monte Carlo

`ToyStudy` repeats the experiment many times, to check that a fit is unbiased and has correct errors.

```python
from physanalysis import Fit, ToyStudy

x = np.arange(10.0)

def line(x, a, b):
    return a * x + b

study = ToyStudy(
    fit_factory=lambda y: Fit(line, x, y, p0=[5, 20], method="poisson"),
    data_generator=lambda: rng.poisson(line(x, 5, 20)).astype(float),
    n_toys=200,
    true_values=[5, 20],
    parameter_names=["a", "b"],
).run()

print(study.report())
study.pull_mean(0), study.pull_std(0)    # expected: 0 and 1
study.coverage(parameter=0)              # expected: about 0.68
```

`fit_factory` creates the fit **without** calling `.run()`: `ToyStudy` does it.

| Group | Names |
|---|---|
| Convergence | `n_converged`, `n_failed`, `convergence_rate` |
| Bias | `bias(i)`, `bias_significance(i)`, `pulls(i)`, `pull_mean(i)`, `pull_std(i)` |
| Coverage | `coverage(level, parameter=i)` |
| Values | `fitted_values(i)`, `fitted_errors(i)` |
| Histograms | `fitted_histogram(i)`, `pull_histogram(i)`, `chi2_histogram()`, `p_value_histogram()` |

The result of each toy is a `ToyResult`, with `converged`, `parameters`, `errors`, `chi2`, `ndf`, `p_value` and `nll`.

## Systematic uncertainties

### `SystematicBand`

Adds several variations of a histogram in quadrature.

```python
from physanalysis import SystematicBand

nominal = Histogram1D(rng.normal(50, 10, 5000), bins=20, range=(0, 100))
up = Histogram1D(counts=nominal.counts * 1.04, edges=nominal.edges)
down = Histogram1D(counts=nominal.counts * 0.97, edges=nominal.edges)

band = SystematicBand(nominal)
band.add("scale", up, down)
band.add("luminosity", np.full(20, 0.02), relative=True)     # 2% in each bin, symmetric
band.total_errors(include_stat=False)                    # error for each bin
h_up, h_down = band.envelope()
print(band.report())
```

Other methods: `names`, `breakdown()`, `relative_errors()`, `remove(name)`. If the downward variation is missing, the mirrored one is used. With `SystematicBand(nominal, symmetrise=True)` the two variations are averaged. Each variation is a `SystematicVariation`, with `delta_up` and `delta_down`.

The sources are assumed to be **independent** of each other.

### `MorphedTemplate`

Moves continuously from the nominal histogram to its variations, as a function of a parameter θ: 0 is the nominal, +1 and −1 the two variations.

```python
from physanalysis import MorphedTemplate

template = MorphedTemplate(nominal, up, down, name="scale")
template.evaluate(0.5)                   # contents halfway to "up"
template.as_histogram(-1.0)              # same contents as "down"
```

The interpolation is linear in θ, with different slopes for positive and negative θ, and continues beyond ±1.
