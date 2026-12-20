# Manual 6: statistics

[Index](README.md) · Previous chapter: [Histogram fits](manual-5-histogram-fits.md) · Next chapter: [Kinematics](manual-7-kinematics.md)

A fit gives numbers; statistics says how far to trust them. In this chapter we see how to give the right error to a count or an efficiency, how to decide whether there is a signal, how to set a limit when there is none, and how to check with simulations that a fit is correct.

## The error of a count

With n observed events the error √n is fine only when n is large. With few events the correct interval for the Poisson mean is **asymmetric**:

```python
import numpy as np
from physanalysis import poisson_interval

for n in (0, 3, 100):
    low, high = poisson_interval(n)
    print(f"n = {n:3d}: [{low:6.2f}, {high:6.2f}]   √n = {np.sqrt(n):5.2f}")
```

```text
n =   0: [  0.00,   1.84]   √n =  0.00
n =   3: [  1.37,   5.92]   √n =  1.73
n = 100: [ 90.02, 111.03]   √n = 10.00
```

With 0 events √n would give a zero error, which makes no sense; the correct interval instead reaches about 1.8 events. With 100 events the two methods nearly agree.

## The efficiency of a detector

The efficiency is the fraction of particles that the detector sees. It is a ratio of counts, but it is not treated like any division: it cannot exceed 1, and near 0 and 1 the errors are asymmetric. We simulate a detector that switches on above 2 GeV:

```python
from physanalysis import Efficiency, Histogram1D
from physcanvas import Canvas, EffPlot

rng = np.random.default_rng(6)
edges = np.linspace(0, 5, 21)
centers = 0.5 * (edges[1:] + edges[:-1])
true = 0.95 / (1 + np.exp(-(centers - 2) / 0.3))        # true efficiency

total = Histogram1D(counts=np.full(20, 40), edges=edges)        # 40 particles per bin
seen = Histogram1D(counts=rng.binomial(40, true), edges=edges)
eff = Efficiency(seen, total)

with Canvas() as c:
    c.draw(EffPlot(eff, label="measured efficiency").color("black"), option="PB")
    c.x_title("Energy [GeV]")
    c.y_title("Efficiency")
    c.legend()
```

![Efficiency with asymmetric errors](img/manual-6-efficiency.png)

`eff.values`, `eff.lower` and `eff.upper` contain the values and the ends of the intervals; the option `"B"` adds the line at 1. The default method is Wilson's; for single counts there is `binomial_interval`.

### Fitting the turn-on curve

A curve like this is described by a sigmoid: a plateau, the threshold where it reaches half of it, and the width of the step. Fitting it as a graph does not work: in the bins with efficiency 0 or 1 one error is zero, and the chi-square cannot deal with it. `eff.Fit` uses instead the **binomial likelihood**, as `TEfficiency::Fit` in ROOT: each bin counts as "k particles seen out of n", and empty or full bins count like the others.

```python
from physanalysis import sigmoid
from physcanvas import Function

fit = eff.Fit(sigmoid)
for name, value, error in zip(fit.parameter_names, fit.parameters, fit.errors):
    print(f"{name:9s} = {value:.3f} ± {error:.3f}")

with Canvas() as c:
    c.draw(EffPlot(eff, label="measured efficiency").color("black"), option="PB")
    c.draw(Function(fit.function, 0, 5, label="sigmoid fit").color("tab:blue"))
    c.x_title("Energy [GeV]")
    c.y_title("Efficiency")
    c.legend()
```

```text
Plateau   = 0.946 ± 0.013
Threshold = 1.953 ± 0.050
Width     = 0.290 ± 0.032
```

![Fit of the turn-on curve](img/manual-6-efficiency-fit.png)

The true values of the simulation are 0.95, 2 GeV and 0.3 GeV: the fit finds them within the errors.

- **Starting values and limits.** They are the typical difficulty of these fits. `sigmoid` estimates its starting values (the plateau from the high bins, the threshold where half is reached) and keeps the plateau between 0 and 1. They can still be given with `p0`, or with `SetParLimits` on a `sigmoid(0, 5)`.
- **Plateau at 100%.** If the plateau reaches 1, the fit fixes it there, says so with a warning and lists it in `fit.at_limit`; the errors of the other parameters are computed with the plateau fixed.
- **Falling curves.** A negative width makes the curve fall, for example for an inefficiency at high energy; the starting estimate notices it by itself.
- **Few events.** With few events per bin the errors are approximate; the result stays correct, but it is worth checking it with toy Monte Carlo, as in the last section.

The [sixth notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/06_scintillator_efficiency.ipynb) goes the whole way on a plateau curve: why the chi-square fails, what happens with wrong starting values, how to read them from the plot, and the choice of the working voltage.

## Is there a signal?

A small peak at 5 GeV over a flat background: is it real or a fluctuation? The **likelihood ratio test** compares the background-only model with the signal plus background one:

```python
from physanalysis import expo, gaus, likelihood_ratio_test

data = np.concatenate([rng.normal(5, 0.3, 50), rng.uniform(0, 10, 500)])
h = Histogram1D(data, bins=50, range=(0, 10))

background_only = h.Fit(expo)
model = (gaus + expo)(0, 10)
model.FixParameter("gaus_Mean", 5).FixParameter("gaus_Sigma", 0.3)
full = h.Fit(model, p0=[5, 5, 0.3, *background_only.parameters])

q, p = likelihood_ratio_test(full.nll, background_only.nll, n_extra_params=1)
print(f"q = {q:.1f}, p-value = {p:.2g}, significance ≈ {np.sqrt(q):.1f} σ")
```

```text
q = 23.4, p-value = 1.3e-06, significance ≈ 4.8 σ
```

- **q** is twice the difference between the −ln L of the two fits: the larger it is, the more the signal improves the description of the data.
- **The significance √q** holds only because position and width of the peak are fixed **before** looking at the data. If you look for the highest peak over the whole spectrum, the probability of finding one by chance grows: this is the *look-elsewhere effect*, explained in the [second notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/02_signal_and_background.ipynb).
- In particle physics one speaks of *evidence* from 3σ and of *discovery* from 5σ.

## No signal: an upper limit

In a window where we expect 3 background events we observe 4. The signal was not seen, but how large could it be at most? The **Feldman-Cousins** method gives the interval for the number of signal events:

```python
from physanalysis import feldman_cousins

for observed in (4, 10):
    low, high = feldman_cousins(observed, 3.0, confidence_level=0.90)
    print(f"{observed:2d} observed, background 3: signal in [{low:.2f}, {high:.2f}] at 90%")
```

```text
 4 observed, background 3: signal in [0.00, 5.60] at 90%
10 observed, background 3: signal in [2.63, 13.50] at 90%
```

With 4 events the interval starts at 0: it is an **upper limit**. With 10 events the interval does not include 0: the signal is there. The switch from limit to interval is automatic, and the interval never contains negative values.

## The limit on a peak: CLs

If the signal has a known shape, for example a peak in a spectrum, it is better to use all the bins, not just one window. This is what the **CLs** method does, used in particle physics experiments:

```python
from physanalysis import cls_limit

shape = np.exp(-0.5 * ((centers - 2.5) / 0.2) ** 2)     # peak at 2.5 GeV, on the bins above

background = Histogram1D(counts=np.full(20, 10.0), edges=edges)  # expected events per bin
signal = Histogram1D(counts=shape / shape.sum(), edges=edges)    # area 1
observed = Histogram1D(counts=rng.poisson(10.0, 20), edges=edges)

limit = cls_limit(observed, background, signal, confidence_level=0.90)
print(f"observed limit: {limit.observed:.1f} events")
low, high = limit.band_1sigma
print(f"expected limit: {limit.expected:.1f} events, 1σ band [{low:.1f}, {high:.1f}]")
```

```text
observed limit: 9.9 events
expected limit: 9.8 events, 1σ band [6.9, 14.4]
```

- Since the signal has area 1, the limit is a **number of events**: a larger signal is excluded at 90%.
- **The expected limit** is what one would get on average without signal; the band contains 68% of the simulated experiments. An observed limit outside the band is a hint worth looking into.
- `background_error=` and `signal_error=` add relative uncertainties on the normalisations. The [third notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/03_u_boson_limit.ipynb) takes the limit all the way to the cross section and the coupling.

## Asymmetric errors from the likelihood

The errors of `fit.report()` come from the curvature of the likelihood at the minimum, that is, they approximate it with a parabola. With few data the curve is not a parabola and the true errors are asymmetric. The **likelihood profile** computes them from the actual shape:

```python
from physanalysis import profile_interval_from_fit
from physcanvas import ParameterScan

few = Histogram1D(rng.normal(5, 1, 25), bins=20, range=(0, 10))
fit = few.Fit(gaus)
sigma = fit.parameters[2]
low, high = profile_interval_from_fit(fit, parameter=2)          # 2 = Sigma
print(f"sigma = {sigma:.2f} ± {fit.errors[2]:.2f} (parabola)")
print(f"sigma = {sigma:.2f} -{sigma - low:.2f} +{high - sigma:.2f} (profile)")

scan = ParameterScan.from_fit(fit, parameter=2, n_points=40)
with Canvas() as c:
    c.draw(scan)
    c.x_title("Sigma")
    c.y_title("−2 Δ ln L")
```

```text
sigma = 0.92 ± 0.13 (parabola)
sigma = 0.92 -0.12 +0.15 (profile)
```

![Likelihood profile](img/manual-6-profile.png)

The 1σ interval is where the curve −2 Δ ln L stays below 1; for 2σ, below 4.

## Is the fit correct? Toy Monte Carlo

How do you know that a fit returns the true value, with the right error? You repeat it on many simulated experiments with known parameters: the **pulls**, (fitted value − true value) / error, must have mean 0 and standard deviation 1. This is what `ToyStudy` does.

```python
from physanalysis import Fit, ToyStudy
from physcanvas import PullPlot

x = np.arange(10.0)

def line(x, a, b):
    return a * x + b

study = ToyStudy(
    fit_factory=lambda y: Fit(line, x, y, p0=[5, 20], method="poisson"),
    data_generator=lambda: rng.poisson(line(x, 5, 20)).astype(float),
    n_toys=300,
    true_values=[5, 20],
    parameter_names=["a", "b"],
).run()

for i, name in enumerate(["a", "b"]):
    print(f"{name}: mean of the pulls {study.pull_mean(i):+.2f}, "
          f"deviation {study.pull_std(i):.2f}, coverage {study.coverage(parameter=i):.2f}")

with Canvas() as c:
    c.draw(PullPlot.from_toy_study(study), option="PS")
    c.x_title("Mean of the pulls, with the 1σ and 2σ bands")
```

```text
a: mean of the pulls -0.11, deviation 0.98, coverage 0.70
b: mean of the pulls +0.01, deviation 1.00, coverage 0.71
```

![Pulls of the toy Monte Carlo](img/manual-6-toys.png)

- **`fit_factory`** receives the simulated data and creates the fit, without calling `.run()`.
- **`data_generator`** simulates an experiment with the true values.
- **The coverage** is the fraction of toys in which the 1σ interval contains the true value: it must be about 0.68.

A mean of the pulls far from 0 means a biased fit; a deviation different from 1, wrong errors. `study.pull_histogram(0)` gives the histogram of the pulls, to fit with a Gaussian.

## Summary

| Question | Tool |
|---|---|
| error of a count | `poisson_interval(n)` |
| error of an efficiency | `Efficiency(passed, total)`, `binomial_interval` |
| is there a signal? | `likelihood_ratio_test(nll1, nll0, n_extra_params=)` |
| limit on a count | `feldman_cousins(observed, background)` |
| limit on a peak | `cls_limit(data, background, signal)` |
| asymmetric errors | `profile_interval_from_fit`, `ParameterScan` |
| is the fit correct? | `ToyStudy`, `PullPlot` |

Systematic uncertainties and other details are on the [Statistics](statistics.md) page. Next chapter: [Kinematics](manual-7-kinematics.md).
