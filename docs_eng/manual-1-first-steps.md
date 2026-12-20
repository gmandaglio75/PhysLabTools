# Manual 1: first steps

[Index](README.md) · Next chapter: [Plots](manual-2-plots.md)

In this chapter we measure the period of a pendulum many times, collect the measurements in a histogram and obtain their mean value and resolution with a fit. These are the three moves everything else builds on: **fill**, **draw**, **fit**.

## Before you start

Install the two packages as explained in the [index](README.md#installation). The examples can be copied into a Jupyter notebook, one cell per block, or into a script. In a script, to see the figures, add at the end:

```text
import matplotlib.pyplot as plt
plt.show()
```

Each chapter is independent: its first block imports everything it needs.

## The measurements

We have no pendulum at hand, so we simulate the measurements: 300 periods taken with a hand-held stopwatch, with a true period of 2.006 s and a resolution of 0.05 s.

```python
import numpy as np
from physanalysis import Histogram1D, gaus

rng = np.random.default_rng(42)          # the seed makes the random numbers repeatable
periods = rng.normal(2.006, 0.05, 300)   # 300 measurements in seconds
periods[:5]
```

`rng` is NumPy's random number generator. With the same seed (42) you will get exactly the numbers of this manual.

## The first histogram

A histogram divides the range into *bins* and counts the measurements that fall in each one:

```python
h = Histogram1D(periods, bins=20, range=(1.8, 2.2))
print(h)
print(h.entries, h.mean, h.std)
```

```text
Histogram1D(n_bins=20, entries=300, sumw=300.0, underflow=0.0, overflow=0.0)
300 2.0038 0.04670717289667612
```

- **`bins` and `range`** set 20 bins, 0.02 s wide, between 1.8 and 2.2 s.
- **`underflow` and `overflow`** count the measurements outside the range: none here.
- **`mean` and `std`** are computed from the bin centres, so they are close to, but not identical with, `periods.mean()` and `periods.std()`.

The contents of the bins and their errors are NumPy arrays:

```python
h.counts[8:12], h.errors[8:12], h.centers[8:12]
```

The error of a bin with n counts is √n, as in ROOT.

## Drawing it

```python
ax = h.Draw("E", label="measurements")   # "E": points with error bars
ax.set_xlabel("Period [s]")
ax.set_ylabel("Measurements / 0.02 s")
ax.legend()
```

![Histogram of the periods](img/manual-1-histogram.png)

`Draw` returns Matplotlib *axes*: with `ax` you can use any Matplotlib command. The other options are `"HIST"` for the outline and `"F"` for a filled histogram. In [chapter 2](manual-2-plots.md) we will see how to polish plots with `physcanvas`.

## The fit

We expect the measurements to follow a Gaussian. The fit finds the parameters that describe them best:

```python
fit = h.Fit(gaus)
print(fit.report())
```

```text
Fit of gaus from 1.8 to 2.2 (20 bins)
Method: Poisson likelihood (min -ln L = 5.27322)

Fit statistics
------------------------------------------------
Mode                 : fit
Data points          : 20
Free parameters      : 3
Degrees of freedom   : 17
Chi-square           : 13.4592
Reduced chi-square   : 0.791719
p-value              : 0.704942

Parameters
------------------------------------------------
Constant             = 51.6356 +/- 3.67161
Mean                 = 2.0038 +/- 0.00269757
Sigma                = 0.0463574 +/- 0.00192481

Parameter correlation matrix
------------------------------------------------
[[ 1.000000e+00 -1.471701e-04 -5.837290e-01]
 [-1.471701e-04  1.000000e+00  2.886983e-04]
 [-5.837290e-01  2.886983e-04  1.000000e+00]]
```

How to read it:

- **Method.** A histogram of counts is fitted with the Poisson likelihood, the right choice even with few events per bin. It is automatic: we will see more in [chapter 5](manual-5-histogram-fits.md).
- **Parameters.** `Mean` is the period, `Sigma` the resolution of the stopwatch, `Constant` the height of the peak. The true value (2.006 s) is less than one error away from the estimate.
- **Chi-square and p-value** tell whether the Gaussian fits. A very small p-value, below 0.01, would point to a problem.

The numbers can also be read one by one:

```python
fit.parameters                           # array: Constant, Mean, Sigma
fit.errors
period = fit.function.GetParameter("Mean")
error = fit.function.GetParError("Mean")
print(f"T = {period:.4f} ± {error:.4f} s")
```

```text
T = 2.0038 ± 0.0027 s
```

The error on the mean (0.0027 s) is much smaller than the resolution (0.05 s): it is about σ/√N, because we have 300 measurements.

## Data and fit together

After a fit, `Draw` also draws the curve:

```python
ax = h.Draw("E", label="measurements")
ax.set_xlabel("Period [s]")
ax.legend()
ax.figure.savefig("period.png")          # save the figure
```

![Histogram with the fit](img/manual-1-fit.png)

`ax.figure` is the Matplotlib figure, saved as PNG, PDF or SVG according to the extension.

## Summary

| Move | Code |
|---|---|
| fill a histogram | `Histogram1D(data, bins=, range=)` |
| read its contents | `counts`, `errors`, `centers`, `mean`, `std` |
| draw it | `h.Draw("E")` |
| fit it | `fit = h.Fit(gaus)`, then `fit.report()` |
| read a parameter | `fit.function.GetParameter("Mean")`, `GetParError` |

All the details are on the [Histograms](histograms.md) page. Next chapter: [Plots](manual-2-plots.md).
