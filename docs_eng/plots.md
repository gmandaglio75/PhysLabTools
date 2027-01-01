# Plots with `physcanvas`

[Index](README.md)

For a quick plot, `h.Draw()`, `g.Draw()` and `f.Draw()` are enough: see [Histograms](histograms.md), [Measured points](graphs.md) and [Functions](functions.md). This page is about more refined plots.

`physcanvas` also works without `physanalysis`: it accepts any object with the same attributes, for example `counts` and `edges` for a histogram.

## The active canvas

As in ROOT, the last canvas created is the active one: `h.Draw()`, `g.Draw()` and `f.Draw()` draw there.

```python
import numpy as np
from physanalysis import Graph1D, Histogram1D, gaus
from physcanvas import Canvas

rng = np.random.default_rng(1)
h = Histogram1D(rng.normal(5, 0.5, 1000), bins=50, range=(0, 10))
g = Graph1D([1, 2, 3], [2.1, 3.9, 6.2], yerr=0.2)

c = Canvas("Mass distribution", style="root")
h.Draw("E", label="data")
gaus(0, 10, [80, 5, 0.5]).Draw("same", color="red", label="model")
c.x_title("Mass [GeV]")
c.save("mass.pdf")

c2 = Canvas("Comparison")
c2.Divide(2, 1)                          # two pads side by side
h.Draw()                                 # in the first
c2.cd(2).logy()
g.Draw("AP")                             # in the second
c.cd()                                   # the first canvas is active again
```

- **Without `"same"`** the new drawing replaces the existing one. Titles and logarithmic scales remain.
- **Without a canvas** `Draw()` opens a new figure.
- **Pads** are numbered from 1, along the rows. The methods of the canvas (`x_title`, `logy`, `draw`…) act on the one chosen with `cd`.
- If you create a figure with Matplotlib, the canvas is no longer active until you call `c.cd()`.

> **In Jupyter** figures are closed at the end of each cell, and the active canvas with them. To continue a drawing in another cell, start with `c.cd()`.

| Method | Use |
|---|---|
| `cd()`, `cd(n)` | makes the canvas active, or its pad n |
| `Divide(columns, rows)` | divides a canvas that is still empty |
| `Divide(2, 2, share="xy", labels=True)` | shared axes (`"x"` along the columns, `"y"` along the rows) and letters (a), (b), (c), (d) |
| `clear()` | empties the current pad |
| `drawing()` | style of the canvas for Matplotlib commands: `with c.drawing() as ax: ax.plot(x, y)` |

`active_canvas()` returns the active canvas, or `None`.

### Seeing figures in the terminal

In the Python terminal, Matplotlib opens the window of a figure only with `plt.show()` or `c.show()`. To see it at once, as in ROOT, turn on interactive mode:

```python
import physcanvas

physcanvas.set_interactive(True)         # every Draw() and every Canvas open their window at once
g.Draw()
physcanvas.set_interactive(False)        # back to the behavior of Matplotlib
```

- **The prompt stays free**: you can keep typing commands with the window open, and the figure is updated.
- **Figures already created** appear as soon as you call `set_interactive(True)`.
- **The `with` block** closes the figure at the end: in the terminal, use the canvas without `with`.
- **In scripts** leave it off: in interactive mode `plt.show()` does not wait, and the script ends by closing the windows. In Jupyter it is not needed.

### Plots that update

`c.update()` redraws the canvas while the program goes on, for example during data taking. `c.animate()` prepares an animation whose frames are already known, and saves it as a GIF.

```python
import numpy as np
from physanalysis import Histogram1D
from physcanvas import Canvas

rng = np.random.default_rng(1)
h = Histogram1D(bins=50, range=(0, 10))
c = Canvas("Data taking")
for _ in range(10):
    h.fill(rng.normal(5, 1, 100))        # the new data
    h.Draw("HIST")
    if not c.update(0.05):               # window closed: stop
        break
c.show()

c = Canvas("Wave")
c.x_range(0, 10).y_range(-1, 1)
x = np.linspace(0, 10, 200)
line, = c.axes.plot([], [])
animation = c.animate(lambda n: line.set_data(x[:n], np.sin(x[:n])), range(0, 201, 20))
animation.save("wave.gif")
c.show()
```

| Method | Use |
|---|---|
| `update(pause=0.01)` | shows the canvas as it is now and gives the window `pause` seconds to respond, as `c->Update()` followed by `gSystem->ProcessEvents()`. Returns `False` if the window was closed |
| `animate(frame, frames, interval=50, repeat=False)` | `frame(i)` changes the canvas for frame `i`; `interval` is in milliseconds. Returns the animation, which is saved with `save("file.gif")` |

- **In Jupyter** `update` replaces the output of the cell, including the lines already printed, and always returns `True`: put a limit on the loop. The animation appears as a GIF.
- **`frame` must depend only on `i`**: it is run again from the beginning to show and to save.
- **Do not update at every event**: a drawing takes hundredths of a second. A few updates per second are enough.

[Chapter 9 of the manual](manual-9-live.md) explains step by step how to build a live plot. The [eighth notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/08_animation.ipynb) starts from these examples and builds a small online monitor for a DAQ.

## `Canvas`, explicitly

With `c.draw(...)` you always see where each drawing goes, whatever the active canvas is: it is the safest way for elaborate plots.

```python
import numpy as np
from physanalysis import Efficiency, Fit, Histogram1D, Histogram2D, SystematicBand, ToyStudy, gaus
from physcanvas import Canvas, ConfidenceBand, Function, GraphErrors, HistPlot

rng = np.random.default_rng(1)
h = Histogram1D(rng.normal(5, 0.5, 1000), bins=50, range=(0, 10))
fit = h.Fit(gaus)

with Canvas("Mass distribution", style="root") as c:
    c.draw(HistPlot(h, label="data").color("black"), option="E")
    c.draw(ConfidenceBand.from_fit(fit, label="1σ band").fill_color("red").fill_alpha(0.2))
    c.draw(Function.from_fit(fit, label="fit").color("red"))
    c.x_title("Mass [GeV]")
    c.y_title("Events")
    c.legend()
    c.save(["mass.pdf", "mass.png"])
    c.show()
```

> **The `with` block closes the figure when it ends.** To see it, call `c.show()` before the end, also in Jupyter. The style applies only to the canvas; inside the block it also applies to Matplotlib commands.

| Method | Use |
|---|---|
| `draw(object, option=)` | draws an object, or a histogram directly |
| `graph(x, y)`, `graph_errors(x, y, xerr=, yerr=)` | shortcuts for plots of points |
| `title`, `x_title`, `y_title` | titles |
| `x_range(a, b)`, `y_range(a, b)`, `logx()`, `logy()` | axes |
| `grid()`, `minor_ticks()` | grid and minor ticks |
| `annotate(text, x=, y=, bold=)` | text; the coordinates go from 0 to 1 |
| `legend()` | legend of the objects with a `label` |
| `twin_y(title)` | second y axis, returns a new `Canvas` |
| `save(file)`, `show()`, `close()`, `tight_layout()` | output |

`c.axes` and `c.figure` are the Matplotlib objects: any of its commands can be used. `Canvas(ax=...)` draws on existing axes.

### Custom legend

```python
from physcanvas import Legend

with Canvas() as c:
    points = HistPlot(h)
    c.draw(points, option="E")
    c.legend(Legend().position("upper left").title("Samples").frame(False)
             .font_size(10).columns(1).alpha(0.8).add(points, "data"))
```

## Styles and colors

```python
from physcanvas import Palette, Style, available_styles, style_preset

available_styles()                       # default, publication, lecture, root, atlas, cms, minimal, nab
style_preset("lecture")                  # Matplotlib parameters
Palette.available()                      # okabe_ito, wong, atlas, cms, tab10, grayscale

with Canvas(palette="okabe_ito") as c:   # a different color for each object
    c.draw(HistPlot(h))
    c.draw(HistPlot(h.scale(0.5)))

p = Palette("okabe_ito")
p.next(), p[2], p.reset()
Palette.colors("cms")                    # the list of colors
```

- `lecture` has large fonts, suitable for projection. `okabe_ito` can also be distinguished by color-blind readers.
- The `atlas`, `cms` and `nab` styles only imitate the appearance: do not use the names of the collaborations on data that are not theirs.

Every object is modified with chainable methods: `color`, `alpha`, `line_color`, `line_style`, `line_width`, `marker_color`, `marker_style`, `marker_size`, `fill_color`, `fill_alpha`, `error_color`, `error_width`, `error_capsize`, `set_label`.

`Style` collects the same settings, to reuse them: `HistPlot(h, style=Style(color="navy", line_width=2))`. The names are the same as the methods, except `marker` (symbol), `capsize` and `error_line_width`. A `Style` object cannot be modified: `updated(...)` creates a new one.

### One style for all the figures

`set_style` does what `gROOT->SetStyle` does in ROOT: call it once, at the beginning, and it applies to all the following figures, including those of `h.Draw()` and of Matplotlib.

```python
from physcanvas import set_style

set_style("nab")                         # large fonts, thick frame, ticks on all sides
set_style("nab", {"font.size": 20})      # with some Matplotlib parameters changed
h.Draw("E")
set_style()                              # back to the initial situation
```

- A canvas with `style=` uses only its own style, not that of the session.
- The `nab` style comes from the `rootlogon.C` of the Nab collaboration, with its color scale for 2D histograms. The scale is not uniform and can show edges that are not in the data: for results `.colormap("viridis")` is better.

To have it always, as with `~/.rootlogon.C`, create the file `~/.ipython/profile_default/startup/physcanvas.py`, which IPython and Jupyter run when they start:

```text
from physcanvas import set_style
set_style("nab")
```

Those who receive your notebook do not have that file: if the look matters, write `set_style` in the notebook too.

## Objects and options

The option is passed to `c.draw(object, option="...")`. Letters can be combined.

| Object | Draws | Options |
|---|---|---|
| `HistPlot(h)` | histogram | `"H"` outline (default), `"HF"` filled, `"E"` points with errors |
| `Hist2DPlot(h2)` | color map | `"Z"` color scale (default) |
| `Graph(x, y)` | line and points | `"L"`, `"P"`, `"LP"` (default) |
| `GraphErrors(x, y, xerr=, yerr=)` | points with errors; for asymmetric errors, two rows `(low, high)` | `"P"` (default), `"L"`, `"LP"` |
| `Function(f, xmin, xmax, parameters=)` | curve | |
| `Function2D(f, xmin, xmax, ymin, ymax)` | map of f(x, y) | `"Z"` (default), `"C"` contour lines |
| `ConfidenceBand(x, low, high)` | band | `"L"` adds the edges |
| `HistStack()` | stacked histograms | `"F"` (default), `"L"` outlines, `"E"` total errors |
| `EffPlot(eff)` | efficiency | `"P"` (default), `"L"`, `"B"` line at 1 |
| `SystematicBandPlot(band)` | systematic band | `"S"` solid, without hatching |
| `PullPlot(names, pulls)` | parameter pulls | `"B"` bars (default), `"P"` points, `"S"` 1σ and 2σ bands |

In `HistPlot` the `"E"` option overrides the others. To have a filled histogram *and* points, draw it twice.

```python
from physcanvas import EffPlot, Function2D, Graph, Hist2DPlot, HistStack, SystematicBandPlot

h2 = Histogram2D(rng.normal(size=2000), rng.normal(size=2000), bins=(30, 30))
with Canvas() as c:
    c.draw(Hist2DPlot(h2).colormap("viridis").colorbar_title("Events"))

with Canvas() as c:
    c.draw(Function2D(lambda x, y: np.exp(-x**2 - y**2), -2, 2, -2, 2)
           .resolution(100, 100).colormap("plasma").clim(0, 1), option="ZC")

stack = (HistStack().add(h.scale(0.3), label="background", color="C0")
         .add(h, label="signal", color="C1"))
band = SystematicBand(h).add("scale", np.full(h.n_bins, 0.05), relative=True)
with Canvas() as c:
    c.draw(stack, option="FE")
    c.draw(SystematicBandPlot(band, include_stat=False).color("gray"))
    c.legend()
stack.total, stack.total_errors, stack.edges

total = Histogram1D(counts=np.full(10, 50), edges=np.arange(11.0))
passed = Histogram1D(counts=rng.binomial(50, 0.8, 10), edges=np.arange(11.0))
with Canvas() as c:
    c.draw(EffPlot(Efficiency(passed, total)), option="PB")

with Canvas() as c:
    c.draw(Graph([0, 1, 2], [0, 1, 4]).marker_style("s"), option="LP")
```

Other methods: `Function.from_fit`, `evaluate`, `sample`, `n_points`, `npoints`, `x_range`, `set_parameter`, `set_parameters`; `Function2D.log_scale`; `ConfidenceBand.from_fit`, `edges`.

### Lines, text and shapes

```python
from physcanvas import Arrow, Band, Box, HLine, Line, Text, VLine

with Canvas() as c:
    c.draw(h)
    c.draw(HLine(50).line_style("--"))
    c.draw(VLine(5).color("red"))
    c.draw(Band(4, 6).fill_color("gold").fill_alpha(0.2))        # orientation="horizontal" for y
    c.draw(Box(1, 10, 3, 40).fill_color("lightblue"))
    c.draw(Line(0, 0, 4, 40))
    c.draw(Arrow(8, 60, 5.5, 70))
    c.draw(Text(0.05, 0.9, "note", coordinates="axes"))
```

## Two pads: `CanvasSplit`

Main pad above, ratio or pulls below, with the same x axis.

```python
from physcanvas import CanvasSplit

with CanvasSplit(ratio=0.3, top_title="Data and fit") as (top, bottom):
    top.draw(HistPlot(h, label="data").color("black"), option="E")
    top.draw(Function.from_fit(fit, label="fit").color("red"))
    top.y_title("Events")
    top.legend()
    bottom.draw(GraphErrors(h.centers, fit.pulls, yerr=1.0).color("black"))
    bottom.draw(HLine(0))
    bottom.x_title("Mass [GeV]")
    bottom.y_title("Pull")
    top.save("pulls.png")                # saves both pads
```

With the pads touching (`hspace=0`, the default), if the highest label of the lower y axis would touch the lowest of the upper one, it is left out, as in ROOT.

## Fit and pulls in one command: `fit_figure`

`fit_figure` draws the result of a fit: data, curve and components above, pulls below. It accepts what `h.Fit`, `g.Fit` and `PeakFit(...).run()` return. It needs `physcanvas` 0.9.0 or later.

```python
from physanalysis import pol1
from physcanvas import fit_figure

figure = fit_figure(h.Fit(gaus), x_title="Mass [GeV]", y_title="Events")
figure.save("fit.pdf")

line = fit_figure(g.Fit(pol1), lower="residual", style="root")
line.top.draw(Text(0.6, 0.2, "pendulum", coordinates="axes"))    # more can be added
```

| Option | Effect |
|---|---|
| `lower="pull"` | below, (data − fit) / error, with bands at 1σ and 2σ (default) |
| `lower="residual"`, `lower="ratio"` | below, data − fit or data / fit |
| `components=False` | leaves out the terms of a sum, and the peaks and background of `PeakFit` |
| `labels={"data": "run 12", "gaus": "signal"}` | changes the names in the legend: `"data"`, `"fit"`, `"background"`, `"peaks"` or the name of a function of the sum |
| `legend=False` | removes the legend, which also gives χ²/ndf and the p-value |
| `logy=True` | logarithmic scale, with a range that suits the data |
| `style`, `ratio`, `top_title`, `width`, `height` | as in `CanvasSplit` |

- **The pulls** of a good fit are nearly all between −2 and 2, without a regular pattern.
- **The x axis** covers the range of the fit.
- **Without errors on the points** χ² and p-value are left out, because they would say nothing about the quality of the fit.
- **The result** is a `CanvasSplit`, with the pads `top` and `bottom`.

## Box with numbers: `StatsBox`

```python
from physcanvas import StatsBox

with Canvas() as c:
    c.draw(h)
    c.draw(StatsBox(h, position="upper right"))                  # events, mean, deviation
    c.draw(StatsBox(fit, parameter_names=fit.parameter_names, position="upper left"))
    c.draw(StatsBox.from_dict({"Run": "42"}, position="lower left").add_line("test"))
```

`clear()` removes all lines.

## Likelihood and toys

```python
from physcanvas import ParameterScan, PullPlot, ScanAnimation, ScanPlot

scan = ParameterScan.from_fit(fit, parameter=1, n_points=30)
scan.interval_1sigma, scan.interval_2sigma
with Canvas() as c:
    c.draw(scan)
    c.x_title("Mean")
    c.y_title("−2 Δ ln L")

x = np.arange(10.0)
study = ToyStudy(lambda y: Fit(lambda x, a: a + 0 * x, x, y, p0=[20], method="poisson"),
                 lambda: rng.poisson(20, 10).astype(float), 50, true_values=[20]).run()
with Canvas() as c:
    c.draw(PullPlot.from_toy_study(study), option="PS")
    c.draw(PullPlot.from_fit(fit, true_values=[80, 5, 0.5]))
```

- `ScanPlot(x, delta)` and `ParameterScan.from_arrays(x, delta)` draw a scan computed beforehand. They take Δ(−ln L), as returned by `delta_nll_scan`, and show −2Δ ln L: 1σ is at 1 and 2σ at 4.
- `ScanAnimation([(x, delta), ...]).to_gif("scans.gif")` creates an animation (requires Pillow).

## Exporting

```python
from physcanvas import export_html, export_multi, export_svg

with Canvas() as c:
    c.draw(h)
    export_svg(c, "plot")
    export_html(c, "plot", title="Mass")                         # interactive with mpld3
    export_multi(c, "figure", formats=["pdf", "png"], dpi=200)
```

Without `mpld3`, with `interactive=False`, or if `mpld3` does not work with the installed Matplotlib (it can happen with Python 3.9), the HTML page contains a static image. In the last case a warning appears.

## Exploring in Jupyter: `HistWidget`

```python
from physcanvas import HistWidget

widget = HistWidget(h, x_label="Mass [GeV]", y_label="Events")
c = widget.to_canvas(rebin=2, x_min=3, x_max=7, log_y=True)      # static version
c.close()
```

In a notebook, `widget.show()` displays sliders to merge bins, change the range and switch to a logarithmic scale. It requires `ipywidgets`.
