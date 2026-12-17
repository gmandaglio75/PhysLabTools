# physcanvas

ROOT-inspired physics plotting on top of Matplotlib.

- `Canvas` with ROOT-style draw options, split canvases, legends and palettes
- an active canvas with `cd` and `Divide`, used by the `Draw` methods of `physanalysis`
- `set_interactive()` to see each figure as soon as it is drawn, as in ROOT
- histograms, stacks, graphs with errors, functions and efficiencies
- confidence and systematic bands, likelihood scans and pull plots
- export to HTML, SVG and other formats

See the documentation for a complete guide: [English](../docs_eng/plots.md), [Italian](../docs_ita/grafici.md).

## Installation

From the root of the PhysLabTools repository:

```bash
pip install ./physcanvas
```

Requires Python 3.9 or later, NumPy and Matplotlib. `physcanvas` works on its
own; computing a `ParameterScan` from a fit also needs
[`physanalysis`](../physanalysis/).

## Updating

Get the latest version of the repository (for example with `git pull`), then
reinstall from the root of the repository:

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

MIT, see [LICENSE](LICENSE).
