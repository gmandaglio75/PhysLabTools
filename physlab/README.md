# physlab

Physics analysis toolkit built on NumPy and SciPy.

- 1D and 2D histograms with error propagation, and efficiencies
- binned and unbinned fits, with chi-square, pulls and confidence bands
- random generation from arbitrary 1D and 2D distributions
- phase-space generation and relativistic kinematics
- toy Monte Carlo studies, profile likelihood and Feldman-Cousins intervals
- systematic uncertainty bands and template morphing

## Installation

From the root of the physkit repository:

```bash
pip install ./physlab
```

Requires Python 3.9 or later, NumPy and SciPy.

## Example

Generate events from a Gaussian, histogram them and fit the original sample:

```python
import numpy as np
from physlab import GetRandom, Histogram1D, UnbinnedFit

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

## License

MIT, see [LICENSE](LICENSE).
