# Manual 3: measurements with errors

[Index](README.md) · Previous chapter: [Plots](manual-2-plots.md) · Next chapter: [Functions and simulations](manual-4-functions.md)

A classic lab experiment: measure the period T of a pendulum for several lengths L and obtain the gravitational acceleration g from

T² = (4π² / g) · L

The data are points (L, T) with an error on both coordinates: in `physanalysis` they are a `Graph1D`, the equivalent of ROOT's `TGraphErrors`.

## Reading the measurements from a file

The measurements are in a text file with four columns: L and T, then their errors. Here we write it from the code; usually you will already have it.

```python
from pathlib import Path

import numpy as np
from physanalysis import Graph1D, pol1

Path("pendulum.txt").write_text("""\
# L [m]   T [s]   eL [m]   eT [s]
0.400   1.266   0.002   0.004
0.501   1.420   0.002   0.004
0.599   1.555   0.002   0.004
0.698   1.679   0.002   0.004
0.799   1.791   0.002   0.004
0.898   1.903   0.002   0.004
1.000   2.009   0.002   0.004
1.103   2.099   0.002   0.004
1.199   2.196   0.002   0.004
""")

data = Graph1D.from_file("pendulum.txt")
print(data.n_points, "points")
print(data.x[:3], data.y[:3], data.yerr[:3])
```

```text
9 points
[0.4   0.501 0.599] [1.266 1.42  1.555] [0.004 0.004 0.004]
```

- **The columns** are read as `x y ex ey`, as ROOT does. With two columns they are `x y`, with three `x y ey`.
- **Lines with `#`** are comments and are skipped.
- **A CSV file from a European Excel** uses semicolons and a decimal comma: `Graph1D.from_file("pendulum.csv", delimiter=";", decimal=",", skiprows=1)`, where `skiprows=1` skips the header.

If the numbers are already in Python, the graph is created directly: `Graph1D(L, T, xerr=0.002, yerr=0.004)`. An error can be a number, the same for all points, or an array.

## Linearising

T is not linear in L, while T² is. The errors propagate: if y = T², then σ_y = 2T · σ_T.

```python
L, T = data.x, data.y
squares = Graph1D(L, T**2, xerr=data.xerr, yerr=2 * T * data.yerr)

ax = squares.Draw(label="measurements")
ax.set_xlabel("L [m]")
ax.set_ylabel("T² [s²]")
```

![T² as a function of L](img/manual-3-points.png)

## Fitting a straight line

`pol1` is the line p0 + p1·x. We start with the chi-square, which only uses the errors on y:

```python
fit = squares.Fit(pol1, method="chi2")
print(fit.report())
```

```text
Fit of pol1 from 0.4 to 1.199 (9 points)
Method: chi-square

Fit statistics
------------------------------------------------
Mode                 : fit
Data points          : 9
Free parameters      : 2
Degrees of freedom   : 7
Chi-square           : 6.19383
Reduced chi-square   : 0.884833
p-value              : 0.517308

Parameters
------------------------------------------------
p0                   = 0.00341214 +/- 0.0133168
p1                   = 4.01813 +/- 0.0176923

Parameter correlation matrix
------------------------------------------------
[[ 1.      -0.94113]
 [-0.94113  1.     ]]
```

From the slope p1 = 4π²/g we obtain g, propagating the error:

```python
p1 = fit.function.GetParameter("p1")
p1_error = fit.function.GetParError("p1")
g = 4 * np.pi**2 / p1
g_error = g * p1_error / p1
print(f"g = {g:.3f} ± {g_error:.3f} m/s²")
```

```text
g = 9.825 ± 0.043 m/s²
```

## Errors on both axes

L has an error too. An error on x moves the point horizontally; for a line of slope p1 it is equivalent to a vertical error p1·σ_x, which the chi-square ignores. When there are `xerr` and `yerr`, the default method is **ODR** (*orthogonal distance regression*), which uses both:

```python
fit_odr = squares.Fit(pol1)                      # "auto": ODR, because there are xerr and yerr
p1 = fit_odr.function.GetParameter("p1")
p1_error = fit_odr.function.GetParError("p1")
g = 4 * np.pi**2 / p1
print(f"g = {g:.3f} ± {g * p1_error / p1:.3f} m/s²")
print(f"chi2/ndf = {fit_odr.chi2:.1f}/{fit_odr.ndf}, p-value = {fit_odr.p_value:.2f}")
```

```text
g = 9.830 ± 0.051 m/s²
chi2/ndf = 4.8/7, p-value = 0.69
```

| Errors given | Method chosen by `Fit` |
|---|---|
| only `yerr` | chi-square |
| `xerr` and `yerr` | ODR |
| none | least squares, with the error estimated from the scatter of the points |

With `method="chi2"` the chi-square is forced even when there are errors on x.

The [seventh notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/07_brewster_reflection.ipynb) shows on a nonlinear curve how much the chi-square and the parameter errors change when the errors on x are added, and compares ODR with ROOT's effective variance.

## Residuals and pulls

A good fit leaves **pulls**, residuals divided by the error, scattered around zero and nearly all between −2 and 2. They are easy to see below the plot, with `CanvasSplit`:

```python
from physcanvas import CanvasSplit, Function, GraphErrors, HLine

with CanvasSplit(ratio=0.3) as (top, bottom):
    top.draw(GraphErrors(L, T**2, xerr=squares.xerr, yerr=squares.yerr, label="measurements")
             .color("black"))
    top.draw(Function.from_fit(fit_odr, label="ODR fit").color("red"))
    top.y_title("T² [s²]")
    top.legend()
    bottom.draw(GraphErrors(L, fit_odr.pulls, yerr=1.0).color("black"))
    bottom.draw(HLine(0).color("red"))
    bottom.x_title("L [m]")
    bottom.y_title("Pull")
```

![Fit and pulls](img/manual-3-pulls.png)

`fit.residuals` contains the residuals, `fit.pulls` the residuals divided by the error. A regular pattern in the pulls, for example a U shape, means that the function does not fit, even if the chi-square is good.

## Fixing a parameter

The model predicts that the line goes through the origin. We can impose it by fixing p0 to zero:

```python
line = pol1(0, 1.3)                              # a function between L = 0 and L = 1.3 m
line.SetParameters(0, 4)
line.FixParameter("p0", 0)
fit_origin = squares.Fit(line)
p1 = line.GetParameter("p1")
g = 4 * np.pi**2 / p1
print(f"g = {g:.3f} ± {g * line.GetParError('p1') / p1:.3f} m/s²")
print(f"chi2/ndf = {fit_origin.chi2:.1f}/{fit_origin.ndf}")
```

```text
g = 9.815 ± 0.017 m/s²
chi2/ndf = 4.9/8
```

With one parameter fewer the error on g shrinks, but only if the hypothesis is true. In a real pendulum L must be measured to the centre of mass: a systematic error on L would show up as a non-zero intercept, and fixing it to zero would hide it. Comparing the two chi-squares helps to decide.

## Summary

| To | Code |
|---|---|
| read a file | `Graph1D.from_file("data.txt")` |
| create points | `Graph1D(x, y, xerr=, yerr=)` |
| draw them | `g.Draw()`, or `GraphErrors` on a canvas |
| fit | `fit = g.Fit(pol1)`; `method="chi2"` to ignore the errors on x |
| fit quality | `fit.chi2`, `fit.ndf`, `fit.p_value`, `fit.pulls` |
| fix a parameter | `f.FixParameter("p0", 0)` |
| pulls below the plot | `fit_figure(fit)`, or `CanvasSplit` to do it by hand |

Asymmetric errors and other details are on the [Measured points](graphs.md) page. Next chapter: [Functions and simulations](manual-4-functions.md).
