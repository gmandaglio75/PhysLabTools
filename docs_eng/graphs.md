# Measured points

[Index](README.md)

`Graph1D` contains points (x, y) with their errors, like ROOT's `TGraphErrors`.

```python
import numpy as np
from physanalysis import Graph1D, pol1

rng = np.random.default_rng(1)
x = np.linspace(0, 10, 12)
y = 2 * x + 1 + rng.normal(0, 0.5, 12)

g = Graph1D(x, y, yerr=0.5)              # a number, or one value per point
fit = g.Fit(pol1)
print(fit.report())

ax = g.Draw(label="data")                # points with errors and last fit
ax.set_xlabel("x")

g.Eval(2.5)                              # interpolation between the points
g.Integral(1, 4)                         # area under the line through the points
```

| Method | Notes |
|---|---|
| `Fit(function, xmin, xmax, p0=, method=)` | see below |
| `Draw(option, ax=, color=, label=, fit=)` | `"P"` points (default), `"L"` line, `"same"` on the current plot. Requires `physcanvas` |
| `Eval(x)`, `Interpolate(x)` | linear; beyond the ends it continues with the slope of the last segment, as in ROOT |
| `Integral(xmin, xmax)` | area between the line and the x axis; nothing is counted beyond the points |
| `GetRandom(size, rng=)` | random numbers with the line as density |
| `copy()` | independent copy |

Properties: `x`, `y`, `xerr`, `yerr`, `n_points`. The points can be in any order. If several points have the same x, `Eval`, `Integral` and `GetRandom` use the mean of their y.

## Fits

Functions, starting values, fixed parameters and limits work as for [histograms](fits.md#fitting-a-histogram). The result is a `GraphFit`: it has everything [`Fit`](fits.md#results) has, plus `function`, `graph` and `range`.

| Errors given | Method chosen by `"auto"` |
|---|---|
| only `yerr` | chi-square |
| `xerr` and `yerr` | ODR, which uses both |
| none | least squares, with the error estimated from the scatter of the points |

```python
with_x = Graph1D(x, y, xerr=0.1, yerr=0.5)
fit = with_x.Fit(pol1)                   # errors on x and y
fit = with_x.Fit(pol1, method="chi2")    # ignores the errors on x
fit = Graph1D(x, y).Fit(pol1, 2, 8)      # without errors, only between 2 and 8
```

- **Without errors** the chi-square equals the degrees of freedom by construction: it does not tell whether the function is suitable.
- With errors on x, parameter limits are not applied during the fit. If the result exceeds them, an error is raised.
- At least one more point than the free parameters is needed.
- If the points are **counts**, use a histogram: with few events the chi-square gives biased results.

## Random numbers from a curve

`GetRandom` is useful when a distribution is known only at some points, for example a spectrum taken from a table. The line does not need to be normalized, but no y can be negative.

```python
spectrum = Graph1D([0, 1, 2, 4, 6], [0, 3, 5, 2, 0])
energies = spectrum.GetRandom(1000, rng=rng)
```

For points measured with large errors the sample also reproduces the fluctuations: it is better to do a fit first and use `fit.function.GetRandom(...)`.
