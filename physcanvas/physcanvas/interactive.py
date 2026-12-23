"""Interactive Jupyter widgets for physcanvas.

Provides ``HistWidget``: an interactive histogram explorer with sliders
for rebin factor, x-range, and y-scale (linear / log).

Requires ``ipywidgets`` (``pip install ipywidgets``). Falls back to a
static plot with a helpful message if ipywidgets is not available.

Typical usage (in a Jupyter notebook)::

    from physanalysis import Histogram1D
    from physcanvas.interactive import HistWidget
    import numpy as np

    rng = np.random.default_rng(0)
    h = Histogram1D(rng.exponential(1, 10_000), bins=100, range=(0, 8))

    widget = HistWidget(h)
    widget.show()

``show()`` returns the ipywidgets ``VBox`` — assign it to the last
expression in a cell to display it inline.

Outside Jupyter (plain scripts), ``HistWidget.to_canvas()`` returns
a standard ``physcanvas.Canvas`` that can be saved normally.
"""
from __future__ import annotations

import numpy as np

from .canvas import Canvas
from .histogram import HistPlot


class HistWidget:
    """Interactive histogram explorer.

    Parameters
    ----------
    histogram : Histogram1D-like
        Must expose ``.counts``, ``.edges``, and optionally ``.sumw2``.
    max_rebin : int, default 16
        Maximum rebin factor available via the slider.
    style : str, optional
        physcanvas style preset. If omitted, the one chosen with :func:`set_style`.
    width, height : int
        Figure size in pixels.
    title : str, optional
        Plot title.
    x_label, y_label : str, optional
    """

    def __init__(
        self,
        histogram,
        *,
        max_rebin: int = 16,
        style: str | None = None,
        width: int = 700,
        height: int = 500,
        title: str = "",
        x_label: str = "",
        y_label: str = "Counts",
    ):
        for attr in ("counts", "edges"):
            if not hasattr(histogram, attr):
                raise TypeError(f"histogram must expose '{attr}'.")

        self._hist = histogram
        self._max_rebin = max(1, int(max_rebin))
        self._style = style
        self._width = width
        self._height = height
        self._title = title
        self._x_label = x_label
        self._y_label = y_label

    # ------------------------------------------------------------------
    # Rebin helper
    # ------------------------------------------------------------------

    def _rebin(self, factor: int):
        """Return (counts, errors, edges) rebinned by integer factor."""
        counts = np.asarray(self._hist.counts, dtype=float)
        edges = np.asarray(self._hist.edges, dtype=float)
        n = len(counts)

        if factor <= 1 or n % factor != 0:
            factor = 1

        if factor == 1:
            if hasattr(self._hist, "errors"):
                errors = np.asarray(self._hist.errors, dtype=float)
            elif hasattr(self._hist, "sumw2"):
                errors = np.sqrt(np.asarray(self._hist.sumw2, dtype=float))
            else:
                errors = np.sqrt(np.abs(counts))
            return counts, errors, edges

        n_new = n // factor
        new_counts = counts.reshape(n_new, factor).sum(axis=1)
        if hasattr(self._hist, "sumw2"):
            new_sumw2 = np.asarray(self._hist.sumw2, dtype=float).reshape(n_new, factor).sum(axis=1)
            new_errors = np.sqrt(new_sumw2)
        else:
            new_errors = np.sqrt(np.abs(new_counts))
        new_edges = np.concatenate((edges[:-1:factor], edges[-1:]))
        return new_counts, new_errors, new_edges

    # ------------------------------------------------------------------
    # Static canvas (no ipywidgets needed)
    # ------------------------------------------------------------------

    def to_canvas(
        self,
        rebin: int = 1,
        x_min: float | None = None,
        x_max: float | None = None,
        log_y: bool = False,
        option: str = "EHF",
    ) -> Canvas:
        """Return a static Canvas with the histogram at given settings."""
        counts, errors, edges = self._rebin(rebin)

        # Build a minimal duck-type histogram
        class _H:
            pass

        h = _H()
        h.counts = counts
        h.edges = edges
        h.errors = errors
        h.centers = (edges[:-1] + edges[1:]) / 2.0

        c = Canvas(
            self._title or None,
            width=self._width,
            height=self._height,
            style=self._style,
        )
        c.draw(HistPlot(h), option=option)
        if self._x_label:
            c.x_title(self._x_label)
        if self._y_label:
            c.y_title(self._y_label)
        if x_min is not None or x_max is not None:
            lo = x_min if x_min is not None else float(edges[0])
            hi = x_max if x_max is not None else float(edges[-1])
            c.x_range(lo, hi)
        if log_y:
            c.logy(True)
        return c

    # ------------------------------------------------------------------
    # Interactive Jupyter widget
    # ------------------------------------------------------------------

    def show(self):
        """Return an ipywidgets VBox for inline display in Jupyter.

        Falls back to a static Canvas if ipywidgets is not installed.
        """
        try:
            import ipywidgets as widgets
            from IPython.display import display
            import matplotlib
            matplotlib.use("module://matplotlib_inline.backend_inline")
            import matplotlib.pyplot as plt
        except ImportError:
            print(
                "ipywidgets not found — showing static plot.\n"
                "Install with: pip install ipywidgets"
            )
            return self.to_canvas()

        edges = np.asarray(self._hist.edges, dtype=float)
        x_lo, x_hi = float(edges[0]), float(edges[-1])
        n_bins = len(self._hist.counts)

        # Valid rebin factors (divisors of n_bins up to max_rebin)
        rebin_options = [
            i for i in range(1, min(self._max_rebin, n_bins) + 1)
            if n_bins % i == 0
        ]

        # Widgets
        rebin_slider = widgets.SelectionSlider(
            options=rebin_options,
            value=1,
            description="Rebin:",
            continuous_update=False,
        )
        xmin_slider = widgets.FloatSlider(
            value=x_lo, min=x_lo, max=x_hi, step=(x_hi - x_lo) / 100,
            description="x min:", continuous_update=False,
        )
        xmax_slider = widgets.FloatSlider(
            value=x_hi, min=x_lo, max=x_hi, step=(x_hi - x_lo) / 100,
            description="x max:", continuous_update=False,
        )
        log_toggle = widgets.ToggleButton(
            value=False, description="Log y", button_style="",
        )
        option_dropdown = widgets.Dropdown(
            options=["EHF", "EH", "E", "F", "HF"],
            value="EHF",
            description="Draw:",
        )

        out = widgets.Output()

        def _redraw(change=None):
            out.clear_output(wait=True)
            with out:
                c = self.to_canvas(
                    rebin=rebin_slider.value,
                    x_min=xmin_slider.value,
                    x_max=xmax_slider.value,
                    log_y=log_toggle.value,
                    option=option_dropdown.value,
                )
                c.show()
                plt.close(c.figure)

        for w in (rebin_slider, xmin_slider, xmax_slider, log_toggle, option_dropdown):
            w.observe(_redraw, names="value")

        _redraw()

        controls = widgets.HBox([rebin_slider, log_toggle, option_dropdown])
        ranges = widgets.HBox([xmin_slider, xmax_slider])
        return widgets.VBox([controls, ranges, out])

    def __repr__(self) -> str:
        n = len(self._hist.counts)
        return f"HistWidget(n_bins={n}, max_rebin={self._max_rebin})"


__all__ = ["HistWidget"]
