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
