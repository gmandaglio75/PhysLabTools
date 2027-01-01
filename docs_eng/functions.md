# Functions and random numbers

[Index](README.md)

## `Function1D`

A function of x with parameters, defined on an interval. It is the equivalent of ROOT's `TF1`.

```python
import numpy as np
from physanalysis import Function1D, gaus

f = gaus(0, 10, [100, 5, 0.5])                           # ready-made function
g = Function1D(lambda t, N, tau: N * np.exp(-t / tau), 0, 10, [40, 2.2])

f.Eval(5)                                                # a number, or an array
f.Integral(4.5, 5.5)                                     # without limits: the whole interval
f.GetCumulative(normalize=True).Eval(5)                  # about 0.5
rng = np.random.default_rng(1)
data = f.GetRandom(1000, rng=rng)
ax = f.Draw(color="red", label="Gaussian")
```

| Method | Notes |
|---|---|
| `Eval(x)` | value at x |
| `Integral(xmin, xmax)` | infinite limits are accepted too |
| `IntegralError(xmin, xmax)` | error on the integral, after a fit |
| `GetCumulative(normalize=)` | new function, integral from `xmin` to x |
| `GetRandom(size, xmin=, xmax=, rng=)` | the function must not be negative |
| `Draw(option, ax=, color=, label=, n_points=)` | `"same"` adds it to the current plot. In a terminal, to see it at once: [`set_interactive`](plots.md#seeing-figures-in-the-terminal) |
| `component(i)` | one term of a sum, by position or name |
| `copy()` | independent copy |

### Parameters

```python
f = gaus(4, 6)                           # parameters still to be set
f.SetParameters(100, 5, 0.5)
f.SetParameter("Mean", 5.1)              # by name or position
f.GetParameter("Mean")
f.FixParameter("Sigma", 0.5)             # constant in fits
f.SetParLimits("Mean", 4.5, 5.5)         # limits in fits
f.ReleaseParameter("Sigma")              # free again, without limits
```

After a fit, `errors`, `covariance` and `GetParError(name)` are also available. Other properties: `parameters`, `parameter_names`, `n_parameters`, `fixed`, `bounds`, `xmin`, `xmax`.

Changing the parameters removes errors and covariance, which would no longer be valid.

## Ready-made functions

| Name | Formula | Parameters |
|---|---|---|
| `gaus` | Constant · exp(−½ ((x − Mean)/Sigma)²) | `Constant`, `Mean`, `Sigma` |
| `expo` | exp(Constant + Slope · x) | `Constant`, `Slope` |
| `pol0`, `pol1`, `pol2`, `pol3` | p0 + p1·x + p2·x² + … | `p0`, `p1`, … |
| `expo_pol(2)`, `expo_pol(3)`… | exp(p0 + p1·x + p2·x² + …) | `p0`, `p1`, … |
| `pol(n)` | polynomial of degree n | `p0` … `pn` |
| `breit_wigner` | Constant / (1 + ((x − Mean)/(Gamma/2))²) | `Constant`, `Mean`, `Gamma` |
| `relativistic_breit_wigner` | Constant · (Mean·Gamma)² / ((x² − Mean²)² + (Mean·Gamma)²) | `Constant`, `Mean`, `Gamma` |
| `crystal_ball` | Gaussian with a power-law tail on the left | `Constant`, `Mean`, `Sigma`, `Alpha`, `N` |
| `sigmoid` | step from 0 to `Plateau`, half way at `Threshold`; falls if `Width` is negative | `Plateau`, `Threshold`, `Width` |

- They are of type `FunctionType`: `gaus(0, 10)` creates a `Function1D`, while `h.Fit(gaus)` creates a new one for each fit.
- `Constant` is the **height** of the peak, not its area.
- In histogram fits the starting values are estimated automatically.

### Sums

```python
from physanalysis import pol1

total = (gaus + pol1)(0, 10, [50, 5, 0.4, 20, 1])
total.parameter_names                    # ['Constant', 'Mean', 'Sigma', 'p0', 'p1']
peak = total.component("gaus")
```

If two terms have parameters with the same name, the function name is added to all of them: `gaus + expo` has `gaus_Constant`, `gaus_Mean`, `gaus_Sigma`, `expo_Constant` and `expo_Slope`. If the same term appears twice, use its position: `component(0)`.

## `GetRandom`

Generates numbers from any density, even if not normalized. It is useful when many samples of the same shape are needed, because the cumulative is computed only once.

```python
from physanalysis import GetRandom

gen = GetRandom(lambda x: x**2 * np.exp(-x), xmin=0, xmax=20, rng=42)
sample = gen.sample(1000)                # or gen(1000)
gen.cdf(3.0)                             # cumulative probability
gen.inverse_cdf(0.5)                     # median
gen.normalization                        # integral of the function
```

`n_grid` (10001) is the number of grid points: increase it for functions with very narrow structures.

## `GetRandom2D`

```python
from physanalysis import GetRandom2D

gen2 = GetRandom2D(lambda x, y: np.exp(-0.5 * (x**2 + y**2 - x * y)),
                   xmin=-4, xmax=4, ymin=-4, ymax=4, nx=201, ny=201, rng=0)
x, y = gen2.sample(1000)
```
