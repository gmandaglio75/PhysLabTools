# Fits

[Index](README.md)

## Which one to use

| Data | Tool |
|---|---|
| a histogram | `h.Fit(...)` |
| points (x, y) with errors | `Graph1D(x, y, yerr=...).Fit(...)`: see [Measured points](graphs.md) |
| points, with full control of the options | `Fit(..., yerr=...)`, also with `method="odr"` |
| single measurements, without a histogram | `UnbinnedFit` |
| an efficiency | `eff.Fit(...)`, with the binomial likelihood: see [Histograms](histograms.md) |

With **few events per bin** the chi-square gives biased results: use the Poisson likelihood, which is the default in `h.Fit`. The [first notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/01_muon_lifetime.ipynb) explains why.

## Fitting a histogram

```python
import numpy as np
from physanalysis import Histogram1D, gaus, pol1

rng = np.random.default_rng(1)
data = np.concatenate([rng.normal(5, 0.3, 400), rng.uniform(0, 10, 1500)])
h = Histogram1D(data, bins=50, range=(0, 10))

peak = h.Fit(gaus, 4.4, 5.6)                             # only in an interval
fit = h.Fit(gaus + pol1, p0=[50, 5, 0.4, 30, 0])         # signal and background
print(fit.report())
```

- **Function.** It can be a ready-made function, a `Function1D` or a Python function. A `Function1D` is updated with the fitted parameters, and its limits and fixed parameters are respected.
- **Starting values.** They are automatic for ready-made functions. Sums and Python functions need them in `p0`.
- **Method.** `"auto"` uses Poisson for unweighted histograms and the chi-square for weighted ones. `"chi2"` forces the chi-square and excludes bins with zero error, as ROOT does.
- **Units.** The function gives the events expected *in a bin*. It is averaged over each bin, so wide bins are also treated correctly.

The result is a `HistogramFit`: it has everything `Fit` has, plus `function`, `histogram`, `range` and `n_excluded` (excluded bins).

### Number of signal events

It is the area of the signal alone divided by the bin width:

```python
signal = fit.function.component("gaus")
width = h.widths[0]
events = signal.Integral() / width
error = signal.IntegralError() / width
```

### Fixed parameters

```python
f = gaus(4, 6)
f.FixParameter("Sigma", 0.3)
h.Fit(f, 4, 6)
f.GetParameter("Mean"), f.GetParError("Mean")
```

## `Fit`: points with errors

```python
from physanalysis import Fit

def line(x, a, b):
    return a * x + b

x = np.linspace(0, 10, 15)
y = line(x, 2, 1) + rng.normal(0, 0.5, 15)

fit = Fit(line, x, y, yerr=np.full(15, 0.5), p0=[1, 0],
          parameter_names=["a", "b"]).run()
fit.parameters, fit.errors
```

The fit starts with `.run()`, which returns the object itself.

| Argument | Meaning |
|---|---|
| `yerr`, `xerr` | errors on y and x; `xerr` is used only by `"odr"` |
| `p0` | starting values, required by `"poisson"` and `"odr"` |
| `bounds` | `([minima], [maxima])`, not used by `"odr"` |
| `fixed` | names or positions of the parameters to keep at their `p0` value |
| `absolute_sigma` | `False` if the errors are only relative to each other |
| `method` | see below |

| `method` | Use |
|---|---|
| `"curve_fit"` or `"chi2"` | chi-square with errors on y (default) |
| `"poisson"` | counts; does not accept `yerr`, and empty bins must be included |
| `"odr"` | errors on x and y |

```python
with_x_errors = Fit(line, x, y, xerr=np.full(15, 0.1), yerr=np.full(15, 0.5),
                    p0=[1, 0], method="odr").run()
slope = Fit(line, x, y, yerr=np.full(15, 0.5), p0=[1, 1],
            parameter_names=["a", "b"], fixed=["b"]).run()
```

### Results

| Name | Meaning |
|---|---|
| `parameters`, `errors`, `covariance`, `correlation` | parameters and uncertainties |
| `chi2`, `ndf`, `reduced_chi2`, `p_value` | goodness of fit |
| `residuals`, `pulls` | residuals, and residuals divided by the error |
| `confidence_band(x, level=)` | `x`, curve, lower limit, upper limit |
| `nll` | −ln L at the minimum, only for `"poisson"` |
| `statistics` | the `FitStatistics` object |
| `report()` | text summary |

```python
x_band, curve, low, high = fit.confidence_band(np.linspace(0, 10, 100), level=0.95)
```

- With `"poisson"` the chi-square is Pearson's. With fewer than a few expected events per bin, the p-value is only indicative.
- If the errors cannot be computed, for example because a parameter is at its limit, `errors` is `None` and a warning appears.

## `UnbinnedFit`: single measurements

It uses every value without binning: it is the most precise choice with few data.

```python
from physanalysis import UnbinnedFit

def shape(x, mu, sigma):                 # no need to normalize it
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)

measurements = rng.normal(2.0, 0.5, 500)
fit = UnbinnedFit(shape, measurements, p0=[1.8, 0.6], xmin=0, xmax=4,
                  bounds=[(None, None), (0.01, None)],
                  parameter_names=["mu", "sigma"]).run()
print(fit.report())
```

- `xmin` and `xmax` are the normalization interval: the data must lie inside it.
- **`bounds` has a different format from `Fit`:** one `(minimum, maximum)` pair for each parameter.
- `extended=True` adds the expected number of events, which must be the first parameter of the function.
- Results: `parameters`, `errors`, `covariance`, `correlation`, `nll`, `report()`. There is no chi-square.

## Composite models

For histogram fits, `gaus + pol1` is enough. With `Fit`, the classes of `physanalysis.model` combine any Python functions:

```python
from physanalysis import CompositeModel, ScaledModel

signal = ScaledModel(shape, name="signal")               # adds an amplitude
background = ScaledModel(lambda x, k: np.exp(-k * x), name="background")
total = signal + background                              # a CompositeModel; also - and *
total.parameter_names, total.n_params
total.evaluate(x, 100, 5, 1, 50, 0.2)                    # or total(x, ...)
```

The parameters are in a row, from left to right. `2.0 * signal` multiplies by a fixed number.

## `FitStatistics`

Computes chi-square, pulls and bands for a fit made with other tools, also with **correlated measurements**:

```python
from scipy.optimize import curve_fit
from physanalysis import FitStatistics

values, covariance = curve_fit(line, x, y, sigma=np.full(15, 0.5), absolute_sigma=True)
stat = FitStatistics(x, y, line, values, data_errors=np.full(15, 0.5),
                     parameter_covariance=covariance)
stat.summary()                           # chi2, reduced_chi2, p_value, ndf
```

| Name | Meaning |
|---|---|
| `data_covariance=` | instead of `data_errors`, for correlated measurements |
| `chi2()`, `reduced_chi2()`, `p_value()`, `ndf`, `n_points` | goodness of fit |
| `residuals`, `pulls(decorrelated=)`, `chi2_contributions()` | residuals and contribution of each point |
| `parameter_errors`, `parameter_correlation` | parameter uncertainties |
| `prediction_at(x)` | values, covariance and errors at new points |
| `prediction_errors`, `confidence_band(x)` | uncertainty of the curve |
| `data_errors`, `covariance(mode)`, `combined_covariance`, `combined_errors` | errors of the data, also added to those of the curve |
| `numerical_jacobian()`, `report()` | derivatives with respect to the parameters, summary |

To compare with a prediction whose errors are independent of the data, use `mode="prediction"`.
