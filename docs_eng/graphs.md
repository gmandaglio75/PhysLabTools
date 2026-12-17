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
| `Draw(option, ax=, color=, label=, fit=)` | `"P"` points (default), `"L"` line, `"same"` on the current plot. Requires `physcanvas`. In a terminal, to see it at once: [`set_interactive`](plots.md#seeing-figures-in-the-terminal) |
| `Eval(x)`, `Interpolate(x)` | linear; beyond the ends it continues with the slope of the last segment, as in ROOT |
| `Integral(xmin, xmax)` | area between the line and the x axis; nothing is counted beyond the points |
| `GetRandom(size, rng=)` | random numbers with the line as density |
| `from_file(file, columns=, delimiter=, decimal=, skiprows=)` | reads the points from a text file, see below |
| `copy()` | independent copy |

Properties: `x`, `y`, `xerr`, `yerr`, `n_points`, and for [asymmetric errors](#asymmetric-errors) `yerr_low`, `yerr_high`, `xerr_low`, `xerr_high`. The points can be in any order. If several points have the same x, `Eval`, `Integral` and `GetRandom` use the mean of their y.

## Reading points from a file

As `TGraphErrors("measurements.txt")` in ROOT, `Graph1D.from_file` reads a text file in columns:

```python
from pathlib import Path

Path("measurements.txt").write_text("""\
# x    y     ey
1.0   2.1   0.2
2.0   3.9   0.2
3.0   6.2   0.3
""")

g = Graph1D.from_file("measurements.txt")
```

| Columns | Read as |
|---|---|
| 2 | `x y` |
| 3 | `x y ey` |
| 4 | `x y ex ey`, as in ROOT |
| 6 | `x y exl exh eyl eyh`, as `TGraphAsymmErrors` |

- **Comments and blank lines** are ignored: lines starting with `#` and empty lines.
- **Other columns**: choose the ones to use with `columns=`, counting from 0 and in the order of the table. For example `columns=(0, 2, 3)` for x, y and ey.
- **CSV**: `delimiter=","`. With a header line without `#`, add `skiprows=1`.
- **Excel in Italian** and other languages with a decimal comma saves CSV files with `;` between columns and numbers such as `2,1`: use `Graph1D.from_file("measurements.csv", delimiter=";", decimal=",", skiprows=1)`. The encodings of Excel are recognized automatically.

## Asymmetric errors

As with ROOT's `TGraphAsymmErrors`, each point can have a different error below and above, or to its left and right:

```python
asymmetric = Graph1D(
    [1, 2, 3, 4], [2.0, 4.1, 5.9, 8.2],
    yerr_low=0.2, yerr_high=[0.5, 0.6, 0.4, 0.7],   # a number, or one value per point
)
asymmetric.yerr_low, asymmetric.yerr_high            # errors below and above
fit = asymmetric.Fit(pol1)
asymmetric.Draw()
```

- **In the fit** each point uses, as in ROOT, the error on the side of the curve: the upper one where the curve passes above the point. The fit is repeated until these choices no longer change, and the report says so.
- **With asymmetric errors on x** (`xerr_low`, `xerr_high`) the fit uses ODR, choosing for each point the error on the side where the curve is.
- **Both sides** must be positive for the fit. An error of zero on one side, for example an efficiency equal to 1, can be drawn but not fitted: for efficiencies there is [`Efficiency`](histograms.md#efficiency).
- `yerr` holds two rows, low and high: it is the form Matplotlib uses, and `Graph1D(x, y, yerr=...)` accepts it too.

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
