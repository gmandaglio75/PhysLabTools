# physplot

ROOT-inspired physics plotting on top of Matplotlib.

- `Canvas` with ROOT-style draw options, split canvases, legends and palettes
- histograms, stacks, graphs with errors, functions and efficiencies
- confidence and systematic bands, likelihood scans and pull plots
- export to HTML, SVG and other formats

## Installation

From the root of the physkit repository:

```bash
pip install ./physplot
```

Requires Python 3.9 or later, NumPy and Matplotlib. `physplot` works on its
own; computing a `ParameterScan` from a fit also needs
[`physlab`](../physlab/).

## Example

```python
import numpy as np
from physplot import Canvas, GraphErrors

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
