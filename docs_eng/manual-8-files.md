# Manual 8: saving and resuming your work

[Index](README.md) · Previous chapter: [Kinematics](manual-7-kinematics.md)

An analysis is rarely done in one go. In this last chapter we save histograms and event tables to resume them later, exchange data with ROOT, read measurements from Excel and export figures.

| Format | When to use it |
|---|---|
| NPZ | to carry on in Python; needs nothing else |
| ROOT | to exchange data with ROOT; needs `pip install "./physanalysis[root]"` |

## Histograms in NPZ

NPZ is NumPy's format. A saved histogram keeps everything: edges, contents, errors and out-of-range events.

```python
import numpy as np
from physanalysis import Events, Histogram1D, gaus

rng = np.random.default_rng(42)
h = Histogram1D(rng.normal(2.006, 0.05, 300), bins=20, range=(1.8, 2.2))
h.save("periods.npz")

restored = Histogram1D.load("periods.npz")
print(restored)
print(np.array_equal(restored.counts, h.counts), np.array_equal(restored.errors, h.errors))
```

```text
Histogram1D(n_bins=20, entries=300, sumw=300.0, underflow=0.0, overflow=0.0)
True True
```

The same holds for `Histogram2D`, with `save` and `load`. A restored histogram is fitted and drawn like the original: `restored.Fit(gaus)`.

## Event tables

For events it is better to save the whole table, not the histograms: you will be able to change cuts and bins without generating or reading the data again.

```python
events = Events({"period": rng.normal(2.006, 0.05, 1000),
                 "length": rng.normal(1.000, 0.002, 1000)},
                metadata={"pendulum": "room 3", "date": "2026-12-20"})
events.save_npz("pendulum.npz")

restored_events = Events.load_npz("pendulum.npz")
print(restored_events.n_events, restored_events.branches, restored_events.metadata)
```

```text
1000 ('period', 'length') {'pendulum': 'room 3', 'date': '2026-12-20'}
```

## Exchanging data with ROOT

With the `root` option installed, histograms and tables are written to and read from ROOT files, with no need for ROOT:

```python
from physanalysis.io import histogram_from_root, histogram_to_root

histogram_to_root(h, "analysis.root", "periods")         # becomes a TH1D
from_root = histogram_from_root("analysis.root", "periods")
print(from_root)

events.save_root("events.root", tree_name="measurements")   # becomes a TTree
print(Events.load_root("events.root", tree_name="measurements").branches)
```

```text
Histogram1D(n_bins=20, entries=300, sumw=300.0, underflow=0.0, overflow=0.0)
('period', 'length')
```

- **Writing a ROOT file replaces any existing file** with the same name.
- In ROOT the file opens as usual: `TFile f("analysis.root"); periods->Draw();`.
- `histogram_from_root` also reads `TH1` histograms created by ROOT.

## Reading measurements from Excel

Lab measurements often end up in an Excel sheet. Saved as CSV by a European-language Excel, the file uses semicolons between columns and a decimal comma:

```python
from pathlib import Path
from physanalysis import Graph1D

Path("pendulum.csv").write_text("""\
L [m];T [s];eL [m];eT [s]
0,400;1,266;0,002;0,004
0,599;1,555;0,002;0,004
0,799;1,791;0,002;0,004
1,000;2,009;0,002;0,004
1,199;2,196;0,002;0,004
""", encoding="utf-8")

data = Graph1D.from_file("pendulum.csv", delimiter=";", decimal=",", skiprows=1)
print(data.x, data.y)
```

```text
[0.4   0.599 0.799 1.    1.199] [1.266 1.555 1.791 2.009 2.196]
```

- **`skiprows=1`** skips the header line, which does not start with `#`.
- **The columns** are `x y ex ey`; to choose others, `columns=(0, 1, 3)` lists them counting from 0.
- A CSV saved by an English-language Excel uses commas between columns and a decimal point: `delimiter=","` is enough.

## Exporting figures

`c.save` chooses the format from the extension, and accepts several files at once:

```python
from physcanvas import Canvas, HistPlot, export_html

with Canvas(style="publication") as c:
    c.draw(HistPlot(h, label="measurements").color("black"), option="E")
    c.x_title("Period [s]")
    c.legend()
    c.save(["period.pdf", "period.png"], dpi=200)
    export_html(c, "period", title="Period of the pendulum")
```

| Format | For |
|---|---|
| PDF, SVG | theses, papers and LaTeX: they are vector formats, sharp at any zoom |
| PNG | slides and web pages; `dpi=` sets the resolution |
| HTML | a page where you can zoom and pan the plot; needs the `html` option |

## Where to go next

You have seen all the main tools. To carry on:

- **The notebooks** show complete analyses: [the muon lifetime](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/01_muon_lifetime.ipynb), [signal and background](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/02_signal_and_background.ipynb), [the U boson limit](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/03_u_boson_limit.ipynb) and [muon decay](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/04_muon_decay.ipynb).
- **The reference pages** explain every option: start from the [index](README.md).
- **The [cheat sheet](cheatsheet.md)** lists classes, methods and arguments on one page.
- **If you know ROOT**, the correspondences are in [Coming from ROOT](from-root.md).

## Summary

| To | Code |
|---|---|
| save and restore a histogram | `h.save("h.npz")`, `Histogram1D.load("h.npz")` |
| save and restore events | `events.save_npz(...)`, `Events.load_npz(...)` |
| ROOT files | `histogram_to_root`, `histogram_from_root`, `save_root`, `load_root` |
| Excel CSV | `Graph1D.from_file(file, delimiter=";", decimal=",", skiprows=1)` |
| figures | `c.save(["f.pdf", "f.png"])`, `export_html(c, "f")` |

All the details are on the [Files](files.md) page.
