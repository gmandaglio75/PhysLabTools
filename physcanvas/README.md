# physcanvas

ROOT-inspired physics plotting on top of Matplotlib.

- `Canvas` with ROOT-style draw options, split canvases, legends and palettes
- an active canvas with `cd` and `Divide`, used by the `Draw` methods of `physanalysis`
- `set_style()` to choose the look of all the figures once, as `gROOT->SetStyle`
- `update()` and `animate()` for plots that change: live monitors of a DAQ, GIF animations
- `set_interactive()` to see each figure as soon as it is drawn, as in ROOT
- `fit_figure()` for the usual figure of a fit, with its pulls below
- histograms, stacks, graphs with errors, functions and efficiencies
- confidence and systematic bands, likelihood scans and pull plots
- export to HTML, SVG and other formats

See the documentation for a complete guide: [English](https://gmandaglio75.github.io/PhysLabTools/plots/), [Italian](https://github.com/gmandaglio75/PhysLabTools/blob/main/docs_ita/grafici.md).

## Installation

```bash
pip install physcanvas
```

From a copy of the [repository](https://github.com/gmandaglio75/PhysLabTools), from its root:

```bash
pip install ./physcanvas
```

Requires Python 3.9 or later, NumPy and Matplotlib. `physcanvas` works on its
own; computing a `ParameterScan` from a fit also needs
[`physanalysis`](https://pypi.org/project/physanalysis/).

## Updating

```bash
pip install --upgrade physcanvas
```

From a copy of the repository, get its latest version (for example with
`git pull`), then reinstall from its root:

```bash
pip install --upgrade ./physcanvas
```

Check the installed version with:

```bash
python -c "import importlib.metadata as m; print(m.version('physcanvas'))"
```

## Uninstalling

```bash
pip uninstall physcanvas
```

`physanalysis` keeps working without `physcanvas`, but its `Draw` methods
need it.

## Example

```python
import numpy as np
from physcanvas import Canvas, GraphErrors

x = np.linspace(0, 10, 11)
y = 2 * x + 1

with Canvas("Linear response") as c:
    c.draw(GraphErrors(x, y, yerr=np.full_like(x, 0.8), label="data"))
    c.x_title("x")
    c.y_title("y")
    c.save("graph.png")
```

## License

MIT, see [LICENSE](https://github.com/gmandaglio75/PhysLabTools/blob/main/physcanvas/LICENSE).
