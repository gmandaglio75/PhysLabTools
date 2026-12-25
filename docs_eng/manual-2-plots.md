# Manual 2: plots

[Index](README.md) · Previous chapter: [First steps](manual-1-first-steps.md) · Next chapter: [Measurements with errors](manual-3-measurements.md)

`h.Draw()` is enough for a quick look at the data. A report or a thesis needs titles, legends, bands and reference lines: that is the job of `physcanvas`. We go back to the pendulum periods of [chapter 1](manual-1-first-steps.md).

## The canvas

A `Canvas` is a sheet on which **objects** are drawn: `HistPlot` for a histogram, `Function` for a curve, `GraphErrors` for points, and so on.

```python
import numpy as np
from physanalysis import Histogram1D, gaus
from physcanvas import Canvas, HistPlot

rng = np.random.default_rng(42)
periods = rng.normal(2.006, 0.05, 300)
h = Histogram1D(periods, bins=20, range=(1.8, 2.2))
fit = h.Fit(gaus)

with Canvas() as c:
    c.draw(HistPlot(h, label="measurements"), option="E")
    c.title("Period of the pendulum")
    c.x_title("Period [s]")
    c.y_title("Measurements / 0.02 s")
    c.legend()
    c.save("period.pdf")
```

![Histogram on a canvas](img/manual-2-canvas.png)

- **`c.draw(object, option=...)`** draws. For `HistPlot` the option `"E"` gives points with errors, `"H"` the outline and `"HF"` a filled histogram.
- **The `with` block** closes the figure at the end, so no figures are left open. To see it in Jupyter or in a script, call `c.show()` before the end of the block.
- **`label`** is the name of the object in the legend.

## Adding the fit

The result of a fit is drawn as a curve, with its **confidence band**: the region where the true curve lies, given the errors of the parameters.

```python
from physcanvas import ConfidenceBand, Function

with Canvas() as c:
    c.draw(ConfidenceBand.from_fit(fit, label="1σ band").fill_color("red").fill_alpha(0.2))
    c.draw(HistPlot(h, label="measurements").color("black"), option="E")
    c.draw(Function.from_fit(fit, label="Gaussian fit").color("red"))
    c.x_title("Period [s]")
    c.y_title("Measurements / 0.02 s")
    c.legend()
```

![Data, fit and confidence band](img/manual-2-fit.png)

Objects are drawn in the order in which you pass them to `draw`: the band first, so that it stays behind the points. Each object is changed with chainable methods: `color`, `line_style`, `line_width`, `marker_style`, `fill_color`, `fill_alpha`…

## Grid and reference lines

A grid helps to read values. The lines `VLine` and `HLine` mark reference values, and `Band` highlights an interval.

```python
from physcanvas import Band, HLine, VLine

mean = fit.function.GetParameter("Mean")
sigma = fit.function.GetParameter("Sigma")
height = fit.function.GetParameter("Constant")

with Canvas() as c:
    c.draw(Band(mean - sigma, mean + sigma, label="mean ± σ").fill_color("gold").fill_alpha(0.3))
    c.draw(HistPlot(h, label="measurements").color("black"), option="E")
    c.draw(Function.from_fit(fit).color("red"))
    c.draw(VLine(2.006, label="true value").color("blue").line_style("--"))
    c.draw(HLine(height / 2, label="half maximum").color("gray").line_style(":"))
    c.grid()
    c.x_title("Period [s]")
    c.legend()
```

![Grid, lines and band](img/manual-2-lines.png)

- **`VLine(x)` and `HLine(y)`** are placed in data coordinates and cross the whole pad. To shorten them: `VLine(x, ymin=0, ymax=0.5)` reaches half the height of the pad, because `ymin` and `ymax` go from 0 to 1.
- **`Band(a, b)`** is a vertical band between x = a and x = b; with `orientation="horizontal"` it is horizontal, between y = a and y = b.
- **`c.grid()`** accepts Matplotlib's arguments: `c.grid(linestyle=":", alpha=0.5)`, or `c.grid(which="both")` together with `c.minor_ticks()` for a fine grid. `c.grid(False)` removes it.
- **A segment** between any two points is drawn with `Line(x1, y1, x2, y2)`, an arrow with `Arrow`.

## Text and numbers on the plot

`StatsBox` writes the results of a fit or the properties of a histogram; `Text` writes wherever you want.

```python
from physcanvas import StatsBox, Text

with Canvas() as c:
    c.draw(HistPlot(h).color("black"), option="E")
    c.draw(Function.from_fit(fit).color("red"))
    c.draw(StatsBox(fit, parameter_names=["Height", "Mean", "Sigma"], position="upper right"))
    c.draw(StatsBox(h, position="upper left"))
    c.draw(Text(0.03, 0.6, "hand-held stopwatch", coordinates="axes"))
    c.x_title("Period [s]")
```

![Boxes with numbers](img/manual-2-stats.png)

With `coordinates="axes"` the position goes from (0, 0), bottom left, to (1, 1), top right: the text stays in the same place even if the data change. Without it, it is in data coordinates.

## Styles and colours

The **style** changes fonts, line widths and the general look; the **palette** gives each object a different colour. Let us compare two pendulums of different lengths:

```python
short = Histogram1D(rng.normal(1.80, 0.05, 300), bins=30, range=(1.6, 2.4))
long = Histogram1D(rng.normal(2.20, 0.05, 300), bins=30, range=(1.6, 2.4))

with Canvas(style="lecture", palette="okabe_ito") as c:
    c.draw(HistPlot(short, label="L = 0.80 m").fill_alpha(0.5), option="HF")
    c.draw(HistPlot(long, label="L = 1.20 m").fill_alpha(0.5), option="HF")
    c.x_title("Period [s]")
    c.legend()
```

![Lecture style and Okabe-Ito palette](img/manual-2-style.png)

| Style | For |
|---|---|
| `default` | general use |
| `publication` | papers and theses |
| `lecture` | projection in class: large fonts |
| `root` | the look of ROOT |
| `minimal` | the bare minimum |

The `okabe_ito` palette can be told apart even with colour blindness. The others are listed by `Palette.available()`.

### One style for the whole session

To avoid repeating `style=` in every canvas, choose the style only once, at the beginning, with `set_style`. It also applies to `h.Draw()` and to Matplotlib figures:

```python
from physcanvas import set_style

set_style("lecture")      # from here on, all the figures
h.Draw("E")
set_style()               # back to the initial style
```

## Several pads and log scale

`Divide(columns, rows)` divides the canvas; `cd(n)` picks the pad on which the following commands act. The tails of a distribution are easier to see on a log scale:

```python
many = Histogram1D(rng.normal(2.006, 0.05, 20000), bins=40, range=(1.8, 2.2))

with Canvas(width=1000, height=400) as c:
    c.Divide(2, 1)
    c.cd(1)
    c.draw(HistPlot(many), option="E")
    c.title("linear scale")
    c.cd(2)
    c.draw(HistPlot(many), option="E")
    c.logy()
    c.y_range(0.5, 5000)
    c.title("log scale")
```

![Two pads](img/manual-2-divide.png)

Pads are numbered from 1, row by row. Axis ranges are set with `x_range(a, b)` and `y_range(a, b)`.

## The ROOT way: the active canvas

If you come from ROOT you can also work without `c.draw`: the last canvas created is the **active** one, and `h.Draw()` draws there. `"same"` adds to the drawing instead of replacing it.

```python
c = Canvas(style="root")
h.Draw("E", label="measurements")
gaus(1.8, 2.2, [50, 2.006, 0.05]).Draw("same", color="green", label="true values")
c.x_title("Period [s]")
c.legend()
c.save("comparison.png")
c.close()
```

![The active canvas](img/manual-2-active.png)

For elaborate plots `c.draw(...)` is safer: you always see where each drawing ends up.

## Seeing the figures

| Where | How |
|---|---|
| Jupyter | without `with` the figure appears by itself; inside `with` call `c.show()` |
| script | `c.show()`, or `plt.show()` at the end |
| Python terminal | `physcanvas.set_interactive(True)`: windows open and update at once, as in ROOT |

For a plot that changes while you watch it, as during data taking, see [chapter 9](manual-9-live.md).

For anything `physcanvas` does not offer there is Matplotlib: `c.axes` are its axes and `c.figure` its figure.

## Summary

| To | Code |
|---|---|
| create a canvas | `with Canvas(style=, palette=) as c:` |
| draw | `c.draw(HistPlot(h), option="E")`, `Function.from_fit(fit)`, `ConfidenceBand.from_fit(fit)` |
| titles and legend | `c.title`, `c.x_title`, `c.y_title`, `c.legend()` |
| grid | `c.grid()`, `c.minor_ticks()` |
| lines and bands | `VLine(x)`, `HLine(y)`, `Band(a, b)`, `Line`, `Arrow` |
| text | `StatsBox(fit)`, `Text(x, y, "...")` |
| axes | `x_range`, `y_range`, `logx()`, `logy()` |
| several pads | `c.Divide(2, 1)`, `c.cd(n)` |
| save | `c.save("figure.pdf")` |

The complete list of objects and options is on the [Plots](plots.md) page. Next chapter: [Measurements with errors](manual-3-measurements.md).
