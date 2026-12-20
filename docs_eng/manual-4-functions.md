# Manual 4: functions and simulations

[Index](README.md) · Previous chapter: [Measurements with errors](manual-3-measurements.md) · Next chapter: [Histogram fits](manual-5-histogram-fits.md)

Before analysing real data it pays to know how to **simulate** them: you know the right answer and can check that the analysis finds it. In this chapter we build the model of an invariant mass spectrum, a peak over a falling background, and generate fake data. In [chapter 5](manual-5-histogram-fits.md) we will fit them.

## A ready-made function

`gaus`, `expo`, `pol1`… create a `Function1D`: a function of x with parameters, defined on a range, like ROOT's `TF1`.

```python
import numpy as np
from physanalysis import Function1D, Histogram1D, expo, gaus

peak = gaus(2.6, 3.6, [100, 3.097, 0.04])        # between 2.6 and 3.6 GeV: height, mean, sigma
print(peak.parameter_names)
print(peak.Eval(3.097), peak.Eval([3.0, 3.1]))
print(f"area = {peak.Integral():.3f}")
```

```text
['Constant', 'Mean', 'Sigma']
100.0 [ 5.28492108 99.71914514]
area = 10.027
```

- **`Eval(x)`** accepts a number or an array, like all NumPy functions. The function can also be called directly: `peak(3.097)`.
- **`Integral(a, b)`** integrates between a and b; without limits, over the whole range. For a Gaussian the area is Constant · σ · √(2π).
- The formulas of the ready-made functions are on the [Functions](functions.md#ready-made-functions) page.

Parameters are read and changed by name or by position:

```python
peak.SetParameter("Sigma", 0.05)
peak.GetParameter("Sigma"), peak.parameters
```

## Your own function

Any Python function of the form `f(x, parameter1, parameter2, ...)` becomes a `Function1D`:

```python
def exponential(m, N, k):
    return N * np.exp(-k * (m - 2.6))

background = Function1D(exponential, 2.6, 3.6, [30, 1.5], parameter_names=["N", "k"])
background.Eval(2.6), background.Eval(3.6)
```

Without `parameter_names` the names are those of the Python function: here `N` and `k`.

## Sums of functions

Ready-made functions can be added. The result has all the parameters, in a row from left to right:

```python
model = (gaus + expo)(2.6, 3.6, [100, 3.097, 0.04, 8, -1.5])
print(model.parameter_names)
signal = model.component("gaus")
background = model.component("expo")
print(f"areas: signal {signal.Integral():.2f}, background {background.Integral():.2f}")
```

```text
['gaus_Constant', 'gaus_Mean', 'gaus_Sigma', 'expo_Constant', 'expo_Slope']
areas: signal 10.03, background 31.25
```

The signal is about a quarter of the total. Since `gaus` and `expo` both have a `Constant` parameter, the names are prefixed with the name of the function. `component` extracts one term of the sum, with its parameters.

```python
from physcanvas import Canvas, Function

with Canvas() as c:
    c.draw(Function(model, 2.6, 3.6, label="total").color("black"))
    c.draw(Function(signal, 2.6, 3.6, label="signal").color("red").line_style("--"))
    c.draw(Function(background, 2.6, 3.6, label="background").color("blue").line_style(":"))
    c.x_title("Mass [GeV]")
    c.legend()
```

![The model and its components](img/manual-4-model.png)

`Function` from `physcanvas` draws any function of x: a `Function1D` or a Python function.

## Simulating an experiment

`GetRandom` draws numbers distributed like the function, which acts as a probability density: only its shape matters, not its normalisation.

```python
rng = np.random.default_rng(3)
masses = model.GetRandom(2000, rng=rng)
h = Histogram1D(masses, bins=50, range=(2.6, 3.6))
print(h)
```

```text
Histogram1D(n_bins=50, entries=2000, sumw=2000.0, underflow=0.0, overflow=0.0)
```

To compare data and model we must go from the density to the **expected events in each bin**: N · f(x) · (bin width) / (area of f).

```python
from physcanvas import HistPlot

width = h.widths[0]
area = model.Integral()

def expected(x):
    return 2000 * model(x) * width / area

with Canvas() as c:
    c.draw(HistPlot(h, label="simulated data").color("black"), option="E")
    c.draw(Function(expected, 2.6, 3.6, label="model").color("red"))
    c.x_title("Mass [GeV]")
    c.y_title("Events / 20 MeV")
    c.legend()
```

![Simulated data and model](img/manual-4-simulated.png)

The same can be done in one step, as in ROOT, with `FillRandom`:

```python
h2 = Histogram1D(bins=50, range=(2.6, 3.6))
h2.FillRandom(model, 2000, rng=rng)
h2.entries
```

## Repeating the experiment

If we repeat the simulation under the same conditions, the data change: these are the **statistical fluctuations** that no real experiment can avoid.

```python
with Canvas(width=900, height=600) as c:
    c.Divide(2, 2)
    for i in range(4):
        c.cd(i + 1)
        trial = Histogram1D(model.GetRandom(2000, rng=rng), bins=50, range=(2.6, 3.6))
        c.draw(HistPlot(trial).color("black"), option="E")
        c.draw(Function(expected, 2.6, 3.6).color("red"))
        c.title(f"experiment {i + 1}")
```

![Four simulated experiments](img/manual-4-toys.png)

Repeating a simulated experiment many times, with *toy Monte Carlo*, is the safest way to know whether an analysis gives correct results. We will do it in [chapter 6](manual-6-statistics.md).

## Any density

To draw many numbers from a density written as a Python function there is the `GetRandom` class: it computes the cumulative distribution only once. For example, the angle of a decay distributed as 1 + cos²θ:

```python
from physanalysis import GetRandom

angle = GetRandom(lambda c: 1 + c**2, xmin=-1, xmax=1, rng=5)
cosines = angle.sample(10000)
print(f"P(cos θ < -0.5) = {angle.cdf(-0.5):.3f}")                   # 0.25 if it were uniform
print(f"fraction in the sample = {np.mean(cosines < -0.5):.3f}")
```

```text
P(cos θ < -0.5) = 0.297
fraction in the sample = 0.297
```

`inverse_cdf(p)` gives the value below which a fraction p of the numbers falls. The density need not be normalised, but it cannot be negative. For two variables there is `GetRandom2D`.

## Summary

| To | Code |
|---|---|
| a ready-made function | `gaus(xmin, xmax, [parameters])`, `expo`, `pol1`, `breit_wigner`… |
| your own function | `Function1D(f, xmin, xmax, [parameters])` |
| values and integrals | `f.Eval(x)`, `f(x)`, `f.Integral(a, b)` |
| parameters | `SetParameter`, `GetParameter`, `parameter_names` |
| sums | `(gaus + expo)(xmin, xmax, [...])`, `component("gaus")` |
| random numbers | `f.GetRandom(n, rng=)`, `h.FillRandom(f, n)`, `GetRandom(density, a, b)` |
| draw a function | `Function(f, xmin, xmax)` on a canvas, or `f.Draw()` |

All the details are on the [Functions and random numbers](functions.md) page. Next chapter: [Histogram fits](manual-5-histogram-fits.md).
