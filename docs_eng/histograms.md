# Histograms

[Index](README.md)

## `Histogram1D`

### Creating and filling

```python
import numpy as np
from physanalysis import Histogram1D

rng = np.random.default_rng(0)
data = rng.exponential(2.0, 5000)

h = Histogram1D(data, bins=50, range=(0, 10))             # from data
h_bins = Histogram1D(data, bins=[0, 1, 2, 5, 10])         # bins of different width
h_weights = Histogram1D(data, bins=50, range=(0, 10), weights=np.full(5000, 0.1))
h_counts = Histogram1D(counts=[4, 9, 2], edges=[0, 1, 2, 3])     # errors = √n
h_empty = Histogram1D(bins=50, range=(0, 10))
h_empty.fill(data)                                        # can be repeated
```

With `counts` you can also give `errors` or `sumw2` (the squared errors), and `entries`.

### Properties

| Property | Meaning |
|---|---|
| `counts`, `errors`, `sumw2` | content, error and sum of squared weights of each bin |
| `edges`, `centers`, `widths`, `n_bins` | edges, centers, widths and number of bins |
| `entries`, `total_entries` | events in the bins; including those out of range |
| `sumw`, `sumw2_total` | sums over all bins |
| `mean`, `std` | mean and standard deviation, computed from the bin centers |
| `underflow`, `overflow` | content below and above the range |
| `underflow_error`, `overflow_error` | their errors |
| `underflow_entries`, `overflow_entries`, `underflow_sumw2`, `overflow_sumw2` | events and squared weights out of range |

### ROOT-style methods

```python
from physanalysis import expo, gaus

fit = h.Fit(expo)                        # see the page on fits
ax = h.Draw("E", label="data")           # data and last fit
h.Integral(1, 3)                         # content between x = 1 and x = 3
h.Interpolate(2.2)                       # interpolation between centers
h.GetCumulative(normalize=True)          # new histogram, reaching 1
h.GetRandom(100, rng=rng)                # numbers distributed like h

simulated = Histogram1D(bins=50, range=(0, 10))
simulated.FillRandom(gaus(0, 10, [1, 5, 0.5]), 1000, rng=rng)   # as in ROOT
simulated.FillRandom(h, 500, rng=rng)    # also from another histogram
```

| Method | Notes |
|---|---|
| `Fit(function, xmin, xmax, p0=, method=)` | see [Fits](fits.md#fitting-a-histogram) |
| `Draw(option, ax=, color=, label=, fit=)` | options can be combined: `"HIST"` outline, `"F"` filled, `"E"` points with errors, `"same"` on the current plot. Returns the Matplotlib axes. Requires `physcanvas`. In a terminal, to see it at once: [`set_interactive`](plots.md#seeing-figures-in-the-terminal) |
| `Integral(xmin, xmax, width=)` | the limits are values of x. A bin cut by a limit counts in proportion |
| `Interpolate(x)` | linear; constant beyond the first and last centers |
| `GetCumulative(forward=, normalize=)` | running sum, from the left or from the right |
| `GetRandom(size, rng=)` | uniform within each bin; without `size` it returns a single number |
| `FillRandom(source, n, rng=)` | adds `n` numbers distributed like a function or a histogram. From a function, only within the range of the histogram |

`Draw` shows the curve of the last `Fit` until the histogram changes; `fit=False` hides it. It draws on the [active canvas](plots.md#the-active-canvas), if there is one, otherwise in a new figure.

### Operations

```python
a = Histogram1D(rng.normal(5, 1, 2000), bins=20, range=(0, 10))
b = Histogram1D(rng.normal(5, 2, 2000), bins=20, range=(0, 10))

total, difference = a + b, a - b
ratio = a / b                            # same as a.ratio(b)
a.scale(0.5)                             # multiplies contents and errors
a.normalize()                            # sum of the contents = 1
a.density()                              # area = 1
a.rebin(4)                               # merges bins in groups of 4
a.slice(2, 8)                            # bins with the center between 2 and 8
a.integral(include_flow=True)            # sum of all bins
low, high = a.poisson_interval()         # Poisson interval for each bin
duplicate = a.copy()
```

- Operations return a **new** histogram. `scale`, `normalize`, `density` and `rebin` accept `inplace=True` to modify the original.
- The two histograms must have the same bins.
- `ratio(other, error="binomial")` is for a first histogram that is a subset of the second. For efficiencies, `Efficiency` (below) is preferable.
- Where the denominator is zero, the ratio is NaN.

`HistogramOperations(counts1, counts2)` offers `sum()`, `difference()` and `ratio()` on plain arrays of counts; each method returns values and errors.

```python
from physanalysis import HistogramOperations

values, errors = HistogramOperations([10, 20], [5, 10]).ratio()
```

## `Histogram2D`

```python
from physanalysis import Histogram2D

x, y = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
h2 = Histogram2D(x, y, bins=(40, 40), range=((-4, 4), (-4, 4)))
h2.fill([0.1], [0.2])

hx = h2.project_x()                      # Histogram1D, summed over y
hy = h2.slice_x(-1, 1)                   # projection on y for x between -1 and 1
h2.rebin(x_factor=2, y_factor=4)
h2.integral(area=True)                   # content multiplied by the bin area
```

| Group | Names |
|---|---|
| Content | `counts` (indices `[x, y]`), `errors`, `sumw2`, `entries`, `sumw`, `sumw2_total`, `shape` |
| Axes | `xedges`, `yedges`, `xcenters`, `ycenters`, `xwidths`, `ywidths`, `bin_areas` |
| Projections | `project_x()`, `project_y()`, `slice_x(a, b)` (on y), `slice_y(a, b)` (on x) |
| Operations | `+`, `scale`, `normalize`, `density`, `rebin`, `integral`, `copy`, `save`, `load` |

`Histogram2D` does not keep events out of range.

## `Efficiency`

Fraction of events passing a selection, with asymmetric errors that are also correct near 0 and 1.

```python
from physanalysis import Efficiency

total = Histogram1D(rng.uniform(0, 100, 2000), bins=10, range=(0, 100))
passed = Histogram1D(counts=rng.binomial(total.counts.astype(int), 0.8), edges=total.edges)

eff = Efficiency(passed, total, method="wilson")         # or passed.efficiency(total)
eff.values, eff.lower, eff.upper
eff.errors_lo, eff.errors_hi                             # distances from the value
```

- `method` can be `"wilson"`, `"clopper-pearson"` (conservative) or `"jeffreys"`.
- Other properties: `passed`, `total`, `edges`, `centers`, `widths`, `n_bins`.
- Plain arrays of counts are also accepted; in that case `edges` and `centers` are not available.
- Bins without events are NaN.

### Fitting an efficiency

```python
from physanalysis import pol0

fit = eff.Fit(pol0)                      # constant efficiency; sigmoid for a threshold
fit.parameters, fit.errors, fit.at_limit
```

It uses the binomial likelihood, as `TEfficiency::Fit` in ROOT: the errors of the points are not needed, and bins with efficiency 0 or 1 count like the others. The function gives the efficiency and is averaged over each bin; it can be a ready-made function, a `Function1D` or a Python function with `p0`. For a turn-on curve there is `sigmoid`, which estimates its starting values. With `sigmoid` the plateau stays between 0 and 1; a parameter that stops on one of its limits is fixed there, with a warning, and listed in `at_limit`. The result is an `EfficiencyFit`, with everything `Fit` has plus `function`, `efficiency` and `range`. It needs an efficiency made from two histograms. [Chapter 6 of the manual](manual-6-statistics.md) shows an example.
