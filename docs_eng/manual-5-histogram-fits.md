# Manual 5: histogram fits

[Index](README.md) · Previous chapter: [Functions and simulations](manual-4-functions.md) · Next chapter: [Statistics](manual-6-statistics.md)

We go back to the spectrum simulated in [chapter 4](manual-4-functions.md): a peak at 3.097 GeV over an exponential background. We want to measure the position and width of the peak and count the signal events. Since the data are simulated, we know the right answers: about 486 signal events out of 2000.

## The data

```python
import numpy as np
from physanalysis import Histogram1D, expo, gaus

true_model = (gaus + expo)(2.6, 3.6, [100, 3.097, 0.04, 8, -1.5])
rng = np.random.default_rng(3)
h = Histogram1D(true_model.GetRandom(2000, rng=rng), bins=50, range=(2.6, 3.6))
```

## Starting values, one piece at a time

A fit looks for the minimum starting from **initial values**. For ready-made functions on their own `physanalysis` estimates them; for a sum they must be given. A good method is to fit the pieces separately first: the background in a region without the peak, the peak in a narrow window.

```python
fit_background = h.Fit(expo, 3.3, 3.6)           # only the right sideband
fit_peak = h.Fit(gaus, 3.0, 3.2)                 # only the peak region
print("background:", fit_background.parameters)
print("peak:", fit_peak.parameters)
```

```text
background: [ 9.90383752 -2.05632027]
peak: [1.15011495e+02 3.09471547e+00 5.62934672e-02]
```

The first argument after the function is the start of the fit range, the second its end. The height of the peak is overestimated, because it includes the background below it; but as a starting point it is good enough.

## The full fit

```python
initial = [*fit_peak.parameters, *fit_background.parameters]
fit = h.Fit(gaus + expo, p0=initial)
print(fit.report())
```

```text
Fit of gaus+expo from 2.6 to 3.6 (50 bins)
Method: Poisson likelihood (min -ln L = 16.2307)

Fit statistics
------------------------------------------------
Mode                 : fit
Data points          : 50
Free parameters      : 5
Degrees of freedom   : 45
Chi-square           : 32.8014
Reduced chi-square   : 0.72892
p-value              : 0.911925

Parameters
------------------------------------------------
gaus_Constant        = 95.0015 +/- 6.72339
gaus_Mean            = 3.09768 +/- 0.00272139
gaus_Sigma           = 0.0400012 +/- 0.00254682
expo_Constant        = 8.18482 +/- 0.287231
expo_Slope           = -1.57054 +/- 0.0971008

Parameter correlation matrix
------------------------------------------------
[[ 1.        0.00172  -0.5702    0.020927 -0.02601 ]
 [ 0.00172   1.       -0.026074  0.057339 -0.055362]
 [-0.5702   -0.026074  1.        0.097524 -0.122229]
 [ 0.020927  0.057339  0.097524  1.       -0.994985]
 [-0.02601  -0.055362 -0.122229 -0.994985  1.      ]]
```

- **Mean and sigma** of the peak agree with the true values, 3.097 and 0.04 GeV.
- **The p-value** says that the model describes the data well.
- **The correlations** show which parameters affect each other: height and width of the peak are anticorrelated (−0.57), and the two background parameters almost completely (−0.99), because `expo_Constant` sets the value of the function at x = 0, far from the data: to stay on the data, a change of the slope must be compensated by a change of the constant.

The method is the Poisson likelihood, chosen by itself because the histogram contains counts. We will soon see why this matters.

## How many signal events

The function gives the expected events in one bin. The signal events are therefore the area of the Gaussian alone divided by the bin width:

```python
signal = fit.function.component("gaus")
width = h.widths[0]
events = signal.Integral() / width
error = signal.IntegralError() / width
print(f"signal: {events:.0f} ± {error:.0f} events")
```

```text
signal: 476 ± 30 events
```

`IntegralError` propagates the errors of the parameters, correlations included. The true value, 486, agrees within one error.

## The final plot

Data, total fit, components, confidence band and pulls below:

```python
from physcanvas import CanvasSplit, ConfidenceBand, Function, GraphErrors, HistPlot, HLine

background = fit.function.component("expo")
with CanvasSplit(ratio=0.3) as (top, bottom):
    top.draw(ConfidenceBand.from_fit(fit).fill_color("red").fill_alpha(0.25))
    top.draw(HistPlot(h, label="data").color("black"), option="E")
    top.draw(Function.from_fit(fit, label="signal + background").color("red"))
    top.draw(Function(background, 2.6, 3.6, label="background").color("blue").line_style("--"))
    top.y_title("Events / 20 MeV")
    top.legend()
    bottom.draw(GraphErrors(h.centers, fit.pulls, yerr=1.0).color("black"))
    bottom.draw(HLine(0).color("red"))
    bottom.x_title("Mass [GeV]")
    bottom.y_title("Pull")
```

![Signal and background fit, with pulls](img/manual-5-fit.png)

Writing it by hand lets you choose every detail. For the usual figure one line is enough, with `fit_figure` (from `physcanvas` 0.9.0):

```python
from physcanvas import fit_figure

names = {"gaus": "signal", "expo": "background"}
figure = fit_figure(fit, x_title="Mass [GeV]", y_title="Events / 20 MeV", labels=names)
```

![The same figure with fit_figure](img/manual-5-figure.png)

The gray bands are at 1σ and 2σ: in a good fit about two pulls out of three are in the first, and nearly all in the second. The other options are on the [Plots](plots.md) page.

## Poisson or chi-square?

The chi-square assumes that each bin has a Gaussian error √n. With few counts this is not true: a bin with 0 events would have error 0, and in fact it is dropped. Downward fluctuations weigh more than upward ones, and the fit comes out **biased**.

Let us check it with the muon lifetime, 2.2 µs: we repeat 200 times an experiment with only 100 decays and fit with both methods.

```python
lifetime_poisson, lifetime_chi2 = [], []
for _ in range(200):
    times = Histogram1D(rng.exponential(2.2, 100), bins=40, range=(0, 10))
    for method, results in (("poisson", lifetime_poisson), ("chi2", lifetime_chi2)):
        trial = times.Fit(expo, method=method)
        results.append(-1 / trial.function.GetParameter("Slope"))

print(f"Poisson:     τ = {np.mean(lifetime_poisson):.2f} µs, spread {np.std(lifetime_poisson):.2f}")
print(f"chi-square:  τ = {np.mean(lifetime_chi2):.2f} µs, spread {np.std(lifetime_chi2):.2f}")
```

```text
Poisson:     τ = 2.22 µs, spread 0.25
chi-square:  τ = 2.65 µs, spread 0.58
```

With Poisson the mean finds 2.2 µs again; with the chi-square it is off by about 20%, and the spread is worse too. This is why `h.Fit` uses Poisson whenever the histogram contains counts. The chi-square is fine for weighted histograms, or when every bin has many events. The [first notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/01_muon_lifetime.ipynb) goes deeper into the subject.

## Without a histogram

With few data you can avoid binning them altogether: `UnbinnedFit` uses each measurement individually. The function is the shape of the distribution; the fit computes its normalisation over the range.

```python
from physanalysis import UnbinnedFit

def decay(t, tau):
    return np.exp(-t / tau)

times = rng.exponential(2.2, 100)
unbinned = UnbinnedFit(decay, times, p0=[2.0], xmin=0, xmax=30,
                       bounds=[(0.1, None)], parameter_names=["tau"]).run()
print(f"τ = {unbinned.parameters[0]:.2f} ± {unbinned.errors[0]:.2f} µs")
```

```text
τ = 2.30 ± 0.23 µs
```

`xmin` and `xmax` are the range over which the shape is normalised: all the data must lie inside it. `UnbinnedFit` starts with `.run()`. It has no chi-square, because there are no bins to compare the function with.

## Summary

| To | Code |
|---|---|
| fit in a range | `h.Fit(gaus, xmin, xmax)` |
| fit a sum | `h.Fit(gaus + expo, p0=[...])` |
| signal events | `component("gaus").Integral() / width`, and `IntegralError` |
| curves | `Function.from_fit(fit)`, `ConfidenceBand.from_fit(fit)` |
| method | Poisson, the default for counts; `method="chi2"` to force the chi-square |
| without bins | `UnbinnedFit(f, data, p0=, xmin=, xmax=).run()` |

All the details are on the [Fits](fits.md) page. Next chapter: [Statistics](manual-6-statistics.md).
