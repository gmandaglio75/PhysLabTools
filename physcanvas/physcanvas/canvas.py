"""Canvas abstraction built on Matplotlib — physcanvas 0.2.0."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

from .legend import Legend
from .graph import Graph, GraphErrors
from .histogram import Hist2DPlot, HistPlot
from .style import style_preset


class Canvas:
    """ROOT-inspired plotting canvas wrapping a Matplotlib Axes.

    Parameters
    ----------
    name : str, optional
        Axes title.
    width, height : int
        Figure size in pixels (ignored when *ax* is supplied).
    style : str, default "default"
        physcanvas style preset (``"default"``, ``"publication"``,
        ``"lecture"``, ``"root"``, ``"atlas"``, ``"cms"``, ``"minimal"``).
    ax : matplotlib.axes.Axes, optional
        Attach to an existing Axes instead of creating a new figure.
    palette : str or Palette, optional
        Color palette used to auto-color drawables when no explicit color
        is set. Defaults to no auto-coloring (Matplotlib's own cycle).

    New in 0.2.0
    ------------
    - ``palette`` parameter and auto-color cycle
    - :meth:`annotate` — shortcut for corner text (ATLAS-style labels)
    - :meth:`save` — accepts a list of filenames
    - :meth:`twin_y` — secondary y axis
    - :meth:`minor_ticks` — toggle minor ticks
    """

    def __init__(
        self,
        name=None,
        *,
        width=800,
        height=600,
        style="default",
        ax=None,
        palette=None,
    ):
        self.name = name
        self._rc = mpl.rc_context(style_preset(style))
        self._rc.__enter__()

        if ax is None:
            self.figure, self.axes = plt.subplots(
                figsize=(width / 100, height / 100)
            )
        else:
            self.axes, self.figure = ax, ax.figure

        if name:
            self.axes.set_title(name)

        self._drawn: list[tuple] = []

        # Palette for auto-coloring
        if palette is not None:
            from .palette import Palette
            if isinstance(palette, str):
                self._palette = Palette(palette)
            else:
                self._palette = palette
        else:
            self._palette = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _adapt(self, obj):
        """Coerce duck-typed objects to Drawable."""
        if hasattr(obj, "draw"):
            return obj
        # Histogram2D-like
        if hasattr(obj, "xedges") and hasattr(obj, "yedges") and hasattr(obj, "counts"):
            return Hist2DPlot(obj)
        # Histogram1D-like
        if hasattr(obj, "edges") and hasattr(obj, "counts"):
            return HistPlot(obj)
        raise TypeError(f"Cannot draw object of type {type(obj).__name__}.")

    def _auto_color(self, obj):
        """If a palette is active and the object has no color set, assign next."""
        if self._palette is None:
            return
        style = getattr(obj, "style", None)
        if style is None:
            return
        # Only assign when no color at all is set
        if style.color is None and style.line_color is None:
            obj.color(self._palette.next())

    # ------------------------------------------------------------------
    # Core draw
    # ------------------------------------------------------------------

    def draw(self, obj, option=None, **kwargs):
        """Draw a physcanvas Drawable or duck-typed histogram/graph on this Canvas.

        Parameters
        ----------
        obj : Drawable or histogram-like
        option : str, optional
            ROOT-style option string (e.g. ``"E"``, ``"HIST"``).

        Returns
        -------
        Matplotlib artist
        """
        drawable = self._adapt(obj)
        self._auto_color(drawable)
        artist = drawable.draw(self.axes, option=option, **kwargs)
        self._drawn.append((drawable, artist))
        return artist

    # ------------------------------------------------------------------
    # Shortcut draw methods
    # ------------------------------------------------------------------

    def graph(self, x, y, **kwargs):
        obj = Graph(x, y, **kwargs)
        self.draw(obj)
        return obj

    def graph_errors(self, x, y, *, xerr=None, yerr=None, **kwargs):
        obj = GraphErrors(x, y, xerr=xerr, yerr=yerr, **kwargs)
        self.draw(obj)
        return obj

    # ------------------------------------------------------------------
    # Axes configuration
    # ------------------------------------------------------------------

    def title(self, text: str) -> "Canvas":
        self.axes.set_title(text)
        return self

    def x_title(self, text: str) -> "Canvas":
        self.axes.set_xlabel(text)
        return self

    def y_title(self, text: str) -> "Canvas":
        self.axes.set_ylabel(text)
        return self

    def x_range(self, lower, upper) -> "Canvas":
        self.axes.set_xlim(lower, upper)
        return self

    def y_range(self, lower, upper) -> "Canvas":
        self.axes.set_ylim(lower, upper)
        return self

    def logx(self, enabled: bool = True) -> "Canvas":
        self.axes.set_xscale("log" if enabled else "linear")
        return self

    def logy(self, enabled: bool = True) -> "Canvas":
        self.axes.set_yscale("log" if enabled else "linear")
        return self

    def grid(self, enabled: bool = True, **kwargs) -> "Canvas":
        self.axes.grid(enabled, **kwargs)
        return self

    def minor_ticks(self, enabled: bool = True) -> "Canvas":
        """Toggle minor ticks on both axes."""
        if enabled:
            self.axes.minorticks_on()
        else:
            self.axes.minorticks_off()
        return self

    # ------------------------------------------------------------------
    # Annotations — NEW in 0.2.0
    # ------------------------------------------------------------------

    def annotate(
        self,
        text: str,
        *,
        x: float = 0.05,
        y: float = 0.97,
        ha: str = "left",
        va: str = "top",
        fontsize: int | None = None,
        bold: bool = False,
        **kwargs,
    ) -> "Canvas":
        """Place a text label in axes coordinates.

        Designed for collaboration labels such as::

            c.annotate("ATLAS Simulation Preliminary")
            c.annotate("√s = 13 TeV,  139 fb⁻¹", y=0.90)

        Parameters
        ----------
        text : str
        x, y : float
            Axes coordinates (0 = bottom-left, 1 = top-right).
        ha, va : str
            Horizontal / vertical alignment.
        fontsize : int, optional
        bold : bool, default False
        """
        weight = "bold" if bold else "normal"
        fs_kwargs = {"fontsize": fontsize} if fontsize is not None else {}
        self.axes.text(
            x, y, text,
            transform=self.axes.transAxes,
            ha=ha, va=va,
            fontweight=weight,
            **fs_kwargs,
            **kwargs,
        )
        return self

    # ------------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------------

    def legend(self, legend=None, **kwargs):
        """Draw a legend on the canvas.

        Parameters
        ----------
        legend : Legend, optional
            physcanvas Legend configuration. If omitted, Matplotlib's
            automatic legend is used.
        **kwargs
            Forwarded to ``Axes.legend()``.
        """
        if legend is None:
            return self.axes.legend(**kwargs)

        if not isinstance(legend, Legend):
            raise TypeError("legend must be a physcanvas.Legend object.")

        legend_kwargs = legend.matplotlib_kwargs()
        legend_kwargs.update(kwargs)

        if not legend.entries:
            return self.axes.legend(**legend_kwargs)

        handles, labels = [], []
        for obj, label, option in legend.entries:
            handle = None
            for drawable, artist in self._drawn:
                if drawable is obj:
                    handle = artist
                    break
            if handle is None and hasattr(obj, "get_label"):
                handle = obj
            if handle is None:
                raise ValueError(
                    "Legend entry object must have been drawn on this Canvas."
                )
            handles.append(handle)
            labels.append(label)

        return self.axes.legend(handles, labels, **legend_kwargs)

    # ------------------------------------------------------------------
    # Secondary y axis — NEW in 0.2.0
    # ------------------------------------------------------------------

    def twin_y(
        self,
        y_title: str = "",
        *,
        palette: str | None = None,
    ) -> "Canvas":
        """Create a secondary y axis sharing the same x axis.

        Returns a new ``Canvas`` wrapping the twin axes.  Draw on it
        normally; axis labels are set independently.

        Example::

            with Canvas("dual scale") as c:
                c.draw(GraphErrors(x, rate, yerr=drate).color("blue"))
                c.y_title("Rate  [Hz]")

                c2 = c.twin_y(y_title="Efficiency")
                c2.draw(EffPlot(eff).color("red"))
        """
        ax2 = self.axes.twinx()
        if y_title:
            ax2.set_ylabel(y_title)
        twin = Canvas(ax=ax2, palette=palette)
        return twin

    # ------------------------------------------------------------------
    # Layout and output
    # ------------------------------------------------------------------

    def tight_layout(self) -> "Canvas":
        self.figure.tight_layout()
        return self

    def save(self, filename, **kwargs) -> "Canvas":
        """Save the figure.

        Parameters
        ----------
        filename : str or list of str
            One path or a list of paths. Saving to multiple formats in
            one call::

                c.save(["plot.pdf", "plot.png", "plot.svg"])
        **kwargs
            Forwarded to ``Figure.savefig``.
        """
        if isinstance(filename, (list, tuple)):
            for fn in filename:
                self.figure.savefig(fn, **kwargs)
        else:
            self.figure.savefig(filename, **kwargs)
        return self

    def show(self, **kwargs) -> "Canvas":
        plt.show(**kwargs)
        return self

    def close(self) -> None:
        plt.close(self.figure)
        self._rc.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


__all__ = ["Canvas"]
