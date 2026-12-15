# physanalysis

Physics analysis toolkit built on NumPy and SciPy.

- 1D and 2D histograms with error propagation, and efficiencies
- binned (chi-square, Poisson likelihood, ODR) and unbinned fits, with chi-square, pulls and confidence bands
- random generation from arbitrary 1D and 2D distributions
- phase-space generation and relativistic kinematics
- toy Monte Carlo studies, profile likelihood and Feldman-Cousins intervals
- systematic uncertainty bands and template morphing

## Installation

From the root of the PhysLabTools repository:

```bash
pip install ./physanalysis
```

Requires Python 3.9 or later, NumPy and SciPy.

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

## Fitting histograms with few events

A chi-square fit is biased when bins contain few events. Fit the counts with
the Poisson likelihood instead, and keep the empty bins:

```python
from physanalysis import Fit

def peak(x, n, mu, sigma):  # expected events in each bin
    return n * hist.widths * gauss(x, mu, sigma) / (sigma * np.sqrt(2 * np.pi))

fit = Fit(peak, hist.centers, hist.counts, p0=[1800, 1.8, 0.6], method="poisson")
fit.run()
print(fit.report())
```

Weighted histograms are not Poisson distributed: use the default chi-square
fit with their errors. To include uncertainties on x, use `method="odr"`. It
works with SciPy alone, but `scipy.odr` is deprecated: on Python 3.10 or later,
the `odr` extra installs its replacement, `odrpack`.

## ROOT files

With the optional `root` dependencies (`pip install "./physanalysis[root]"`),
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

MIT, see [LICENSE](LICENSE).
