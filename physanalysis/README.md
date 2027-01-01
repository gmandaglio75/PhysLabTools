# physanalysis

Physics analysis toolkit built on NumPy and SciPy.

- 1D and 2D histograms with error propagation, and efficiencies
- measured points with errors on x and y
- binned (chi-square, Poisson likelihood, ODR) and unbinned fits, with chi-square, pulls and confidence bands
- random generation from arbitrary 1D and 2D distributions
- phase-space generation and relativistic kinematics
- toy Monte Carlo studies, profile likelihood and Feldman-Cousins intervals, CLs upper limits
- systematic uncertainty bands and template morphing

See the documentation for a complete guide: [English](https://gmandaglio75.github.io/PhysLabTools/), [Italian](https://github.com/gmandaglio75/PhysLabTools/blob/main/docs_ita/README.md), also as PDF ([English](https://gmandaglio75.github.io/PhysLabTools/pdf/PhysLabTools-eng.pdf), [Italian](https://gmandaglio75.github.io/PhysLabTools/pdf/PhysLabTools-ita.pdf)).

## Installation

```bash
pip install physanalysis                    # add physcanvas for the plots
pip install "physanalysis[all]"             # also ROOT files, ODR and the tests
```

From a copy of the [repository](https://github.com/gmandaglio75/PhysLabTools), from its root:

```bash
pip install ./physanalysis
```

Requires Python 3.9 or later, NumPy and SciPy.

## Updating

```bash
pip install --upgrade physanalysis
```

From a copy of the repository, get its latest version (for example with
`git pull`), then reinstall from its root:

```bash
pip install --upgrade ./physanalysis
```

Check the installed version with:

```bash
python -c "import importlib.metadata as m; print(m.version('physanalysis'))"
```

## Uninstalling

```bash
pip uninstall physanalysis
```

`physcanvas` keeps working without `physanalysis`, except for computing a
`ParameterScan` from a fit.

## Example

Generate events from a Gaussian, histogram them and fit the original sample:

```python
import numpy as np
from physanalysis import GetRandom, Histogram1D, UnbinnedFit

def gauss(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)

data = GetRandom(lambda x: gauss(x, 2.0, 0.5), 0, 5, rng=0).sample(2000)

hist = Histogram1D(data, bins=40, range=(0, 5))
print(hist.mean, hist.std)

fit = UnbinnedFit(gauss, data, p0=[1.8, 0.6], xmin=0, xmax=5,
                  parameter_names=["mu", "sigma"])
fit.run()
print(fit.report())
```

## Working as in ROOT

Histograms, measured points and functions have methods with the names used in ROOT, as
shortcuts for the classes of the package. `Draw` also needs `physcanvas`.

```python
import numpy as np
from physanalysis import Histogram1D, gaus, pol1

rng = np.random.default_rng(1)
data = np.concatenate([rng.normal(5, 0.3, 400), rng.uniform(0, 10, 1500)])
h = Histogram1D(data, bins=50, range=(0, 10))

peak = h.Fit(gaus, 4.4, 5.6)                      # automatic starting values
fit = h.Fit(gaus + pol1, p0=[50, 5, 0.4, 30, 0])  # signal and background
print(fit.report())

signal = fit.function.component("gaus")
width = h.widths[0]
print(f"{signal.Integral() / width:.0f} +/- {signal.IntegralError() / width:.0f} events")

ax = h.Draw("E")                                  # data and last fit
ax.set_xlabel("mass [GeV]")                       # a Matplotlib axes
```

| Method | `Histogram1D` | `Graph1D` | `Function1D` |
|---|---|---|---|
| `Draw(option)` | yes | yes | yes |
| `Fit(function, xmin, xmax)` | yes | yes | |
| `Eval(x)` | `Interpolate(x)` | yes, also `Interpolate(x)` | yes |
| `Integral(a, b)` | yes | yes | yes, and `IntegralError(a, b)` |
| `GetCumulative()` | yes | | yes |
| `GetRandom(n)` | yes | yes | yes |
| `SetParameters`, `FixParameter`, `SetParLimits` | | | yes |

`gaus`, `expo`, `pol0` to `pol3`, `pol(n)`, `expo_pol(n)`,
`breit_wigner`, `relativistic_breit_wigner` and `crystal_ball`
are ready to use. To keep a function or constrain its parameters, create it
with an interval; a Python function works too:

```python
from physanalysis import Function1D

f = gaus(4, 6)
f.FixParameter("Sigma", 0.3)
h.Fit(f, 4, 6)                                    # updates f
print(f.GetParameter("Mean"), f.Eval(5.0))

line = Function1D(lambda x, a, b: a * x + b, 0, 10, [2, 1])
```

`Graph1D` holds measured points, like `TGraphErrors`. With errors on both axes
its fit uses orthogonal distance regression:

```python
from physanalysis import Graph1D

g = Graph1D([1, 2, 3, 4], [2.1, 3.9, 6.2, 7.8], yerr=0.2, xerr=0.05)
print(g.Fit(pol1).report())
g.Draw()
```

`Graph1D.from_file("measurements.txt")` reads the points from a text file in
columns `x y`, `x y ey` or `x y ex ey`, as `TGraphErrors` does. Asymmetric
errors, as in `TGraphAsymmErrors`, are given with `yerr_low=` and `yerr_high=`.

Differences from ROOT:

- `Fit` uses the **Poisson likelihood** for unweighted histograms, ROOT the
  chi-square without the empty bins. Use `method="chi2"` to do the same.
- Functions are averaged over each bin, as with option `"I"` of ROOT.
- The limits of `Histogram1D.Integral` are values of x, not bin numbers.
- In scripts, call `matplotlib.pyplot.show()` to display the plots.

## Fitting histograms with few events

A chi-square fit is biased when bins contain few events. Fit the counts with
the Poisson likelihood instead, and keep the empty bins:

```python
from physanalysis import Fit

few = Histogram1D(rng.exponential(2.0, 40), bins=20, range=(0, 10))

def decay(t, n, tau):  # expected events in each bin
    return n * few.widths / tau * np.exp(-t / tau)

fit = Fit(decay, few.centers, few.counts, p0=[40, 1.5], method="poisson")
fit.run()
print(fit.report())
```

`Histogram1D.Fit` does this by default.

Weighted histograms are not Poisson distributed: use the default chi-square
fit with their errors. To include uncertainties on x, use `method="odr"`. It
works with SciPy alone, but `scipy.odr` is deprecated: on Python 3.10 or later,
the `odr` extra installs its replacement, `odrpack`.

## ROOT files

With the optional `root` dependencies (`pip install "physanalysis[root]"`),
histograms and events can be exchanged with ROOT:

```python
import numpy as np
from physanalysis import Events, Histogram1D
from physanalysis.io import histogram_from_root, histogram_to_root

mass = np.random.default_rng(0).normal(5.28, 0.03, 1000)
histogram_to_root(Histogram1D(mass, bins=50, range=(5.1, 5.5)), "hist.root", "mass")
hist = histogram_from_root("hist.root", "mass")

events = Events({"mass": mass})
events.save_root("events.root")                          # TTree (default)
events.save_root("events_new.root", format="rntuple")    # RNTuple
events = Events.load_root("events_new.root")             # detects the format
```

RNTuple is the successor of TTree. Writing it requires uproot 5.6 or later;
reading files produced by recent ROOT versions may require uproot 5.7, which
needs Python 3.10 or later.

## License

MIT, see [LICENSE](https://github.com/gmandaglio75/PhysLabTools/blob/main/physanalysis/LICENSE).
