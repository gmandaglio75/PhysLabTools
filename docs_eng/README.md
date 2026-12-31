# PhysLabTools documentation

PhysLabTools contains two Python packages for physics, which can be installed separately:

- **`physanalysis`** analyzes data: histograms, fits, random numbers, statistics, kinematics.
- **`physcanvas`** draws plots, in a style inspired by ROOT and based on Matplotlib.

ROOT does not need to be installed.

## Step-by-step manual

For beginners: nine chapters to read in order, with examples to try and the figures they draw.

| Chapter | What you learn |
|---|---|
| [1. First steps](manual-1-first-steps.md) | filling a histogram, drawing it, fitting it |
| [2. Plots](manual-2-plots.md) | canvases, legends, grids, reference lines, styles, several pads |
| [3. Measurements with errors](manual-3-measurements.md) | the pendulum: points from a file, linearisation, fits with errors on x and y, pulls |
| [4. Functions and simulations](manual-4-functions.md) | functions with parameters, sums, simulated data |
| [5. Histogram fits](manual-5-histogram-fits.md) | signal over background, signal events, Poisson versus chi-square |
| [6. Statistics](manual-6-statistics.md) | efficiencies, significance, limits, likelihood profiles, toy Monte Carlo |
| [7. Kinematics](manual-7-kinematics.md) | four-vectors, boosts, decays, Dalitz plots |
| [8. Saving and resuming your work](manual-8-files.md) | NPZ and ROOT files, Excel CSV files, exporting figures |
| [9. Live plots and online monitors](manual-9-live.md) | plots that update, animations and GIFs, the outline of a DAQ |

## Pages

| Page | Contents |
|---|---|
| [Histograms](histograms.md) | `Histogram1D`, `Histogram2D`, efficiencies |
| [Measured points](graphs.md) | `Graph1D`: points with errors |
| [Functions and random numbers](functions.md) | `Function1D`, `gaus`, `expo`, `pol1`…, `GetRandom` |
| [Fits](fits.md) | fits of histograms, points and unbinned data |
| [Peaks](peaks.md) | background, search and fit of several peaks in a spectrum |
| [Statistics](statistics.md) | intervals, limits (Feldman-Cousins, CLs), toy Monte Carlo, systematic uncertainties |
| [Kinematics and events](kinematics.md) | four-vectors, phase space, `Events` |
| [Files](files.md) | saving to NPZ and ROOT |
| [Plots](plots.md) | `physcanvas`: canvases, styles, animations, objects, export |
| [Coming from ROOT](from-root.md) | equivalents and differences |
| [Cheat sheet](cheatsheet.md) | classes, methods and arguments, without explanations |
| [Development](development.md) | how to extend the packages and the documentation |

Nine notebooks show complete examples: [the muon lifetime](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/01_muon_lifetime.ipynb), [signal and background](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/02_signal_and_background.ipynb), [the U boson hidden in the background](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/03_u_boson_limit.ipynb) [muon decay](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/04_muon_decay.ipynb), based on calculations and code by Alessandro Pilloni, [the gamma spectrum](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/05_gamma_spectrum.ipynb), [the plateau curve of a scintillator](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/06_scintillator_efficiency.ipynb), [reflection from glass and Brewster's angle](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/07_brewster_reflection.ipynb), [animation: plots that update, from games to the DAQ](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/08_animation.ipynb) and [the background from the sidebands](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/09_sideband_background.ipynb). They are also available [in Italian](https://github.com/gmandaglio75/PhysLabTools/tree/main/notebooks_ita).

This documentation is also available [in Italian](https://github.com/gmandaglio75/PhysLabTools/blob/main/docs_ita/README.md).

To read it offline or print it, download the PDF: [the whole documentation](https://gmandaglio75.github.io/PhysLabTools/pdf/PhysLabTools-eng.pdf) or [only the manual](https://gmandaglio75.github.io/PhysLabTools/pdf/PhysLabTools-manual-eng.pdf), also [in Italian](https://gmandaglio75.github.io/PhysLabTools/pdf/PhysLabTools-ita.pdf) ([manual](https://gmandaglio75.github.io/PhysLabTools/pdf/PhysLabTools-manuale-ita.pdf)). They are updated with every change.

## Installation

Python 3.9 or later is required. Both packages are on PyPI:

```bash
pip install physanalysis physcanvas
pip install --upgrade physanalysis physcanvas    # to move to the latest version
```

From a local copy of the repository:

```bash
pip install ./physanalysis ./physcanvas
```

> Do not use `pip install physlab` or `physplot`, the old names: on PyPI they belong to other authors.

Some features need optional dependencies, added in square brackets, for example `pip install "physanalysis[root]"`.

| Package | Extra | Needed for |
|---|---|---|
| `physanalysis` | `root` | reading and writing ROOT files |
| `physanalysis` | `odr` | fits with errors on x without `scipy.odr`, now deprecated (Python 3.10+) |
| `physcanvas` | `html` | interactive HTML plots |
| `physcanvas` | `gif` | animations |
| `physcanvas` | `notebook` | `HistWidget` in Jupyter |

## First example

```python
import numpy as np
from physanalysis import Histogram1D, gaus

rng = np.random.default_rng(1)
h = Histogram1D(rng.normal(5, 0.5, 1000), bins=50, range=(0, 10))

fit = h.Fit(gaus)
print(fit.report())

ax = h.Draw("E")              # data and fitted curve
ax.set_xlabel("x")
```

In Jupyter the plot appears by itself. In a script, add `import matplotlib.pyplot as plt` and `plt.show()`.

## Conventions

- **Arrays.** Data, counts and parameters are NumPy arrays.
- **Models.** A function to fit always has the form `f(x, parameter1, parameter2, ...)`.
- **Errors.** Intervals are at 1σ (68.27%) unless stated otherwise.
- **Four-vectors.** The order is `(E, px, py, pz)`, with c = 1.
- **Random numbers.** The `rng` argument accepts a seed or a `numpy.random.Generator`. The same seed gives the same numbers.
- **Capital letters.** Methods starting with a capital letter (`Fit`, `Draw`, `Eval`) follow the names and meaning of ROOT; the others follow Python style.

In Python you can always read the description of an object with `help(Histogram1D)`.
