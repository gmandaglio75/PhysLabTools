"""CanvasSplit — ratio plot / residuals pad layout for physcanvas.

``CanvasSplit`` creates a figure with two vertically stacked axes sharing
the same x axis. The upper pad holds the main distribution; the lower pad
holds residuals, pulls, or a ratio.  This is the ROOT ``TCanvas::Divide``
pattern for the most common HEP use-case.

Usage as a context manager (recommended)::

    from physcanvas import HistPlot
    from physcanvas.split import CanvasSplit

    with CanvasSplit("ratio plot") as (top, bot):
        top.draw(HistPlot(h_data).color("black"))
        top.draw(HistPlot(h_mc).color("steelblue").fill_color("steelblue").fill_alpha(0.3))
        top.y_title("Events / bin")
        top.legend()

        bot.draw(GraphErrors(x, ratio, yerr=ratio_err).color("black"))
        bot.draw(HLine(1).line_style("--").line_color("gray"))
        bot.y_range(0.5, 1.5)
        bot.y_title("Data / MC")

        top.save("ratio.pdf")

The two axes share the x axis: ``bot.x_title(...)`` sets the shared label;
``top.x_title(...)`` is ignored (the bottom pad owns the x axis label).
``top.save(...)`` saves the whole figure. ``Draw`` methods of physanalysis use
the upper pad; call ``bot.cd()`` to draw on the lower one.
"""
from __future__ import annotations

import math

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import Formatter

from .canvas import Canvas, _StyledFigure, _enter_style, _exit_style, _show, load_backend
from .style import _resolve


class _HideLabel(Formatter):
    """Labels of the lower pad, leaving out the one at ``hidden``.

    Wraps the formatter the axis would use, so the labels keep their format.
    """

    def __init__(self, inner):
        self.inner = inner
        self.hidden = None

    def set_axis(self, axis):
        super().set_axis(axis)
        self.inner.set_axis(axis)

    def format_ticks(self, values):
        labels = self.inner.format_ticks(values)
        if self.hidden is None:
            return labels
        return ["" if math.isclose(value, self.hidden, rel_tol=1e-9) else label
                for value, label in zip(values, labels)]

    def __call__(self, x, pos=None):
        return self.inner(x, pos)

    def format_data(self, value):
        return self.inner.format_data(value)

    def format_data_short(self, value):
        return self.inner.format_data_short(value)

    def get_offset(self):
        return self.inner.get_offset()


class _SplitFigure(_StyledFigure):
    """Figure of a CanvasSplit.

    With the pads touching, the lowest label of the upper pad and the highest
    of the lower pad can overlap. Before each drawing, after any change of
    scale or range, the second is left out when they are too close, as in ROOT.
    """

    _pads = None

    def draw(self, renderer):
        if self._pads is not None:
            with self._context():
                self._hide_overlapping_label()
        return super().draw(renderer)

    def _hide_overlapping_label(self):
        top, bottom = self._pads
        formatter = bottom.yaxis.get_major_formatter()
        if not isinstance(formatter, _HideLabel):
            formatter = _HideLabel(formatter)
            bottom.yaxis.set_major_formatter(formatter)
        formatter.hidden = None

        def heights(ax):
            low, high = sorted(ax.get_ylim())
            transform = ax.get_yaxis_transform()
            return {y: transform.transform((0, y))[1]
                    for y in ax.yaxis.get_majorticklocs() if low <= y <= high}

        upper, lower = heights(top), heights(bottom)
        if not upper or not lower:
            return
        highest = max(lower, key=lower.get)
        size = bottom.yaxis.get_major_ticks()[0].label1.get_fontsize() * self.dpi / 72
        if min(upper.values()) - lower[highest] < size:
            formatter.hidden = highest


class CanvasSplit:
    """Two-pad canvas for ratio plots.

    Parameters
    ----------
    name : str, optional
        Figure window title (not shown as a plot title).
    ratio : float, default 0.3
        Fraction of the total figure height given to the **lower** pad.
        0.3 means the bottom pad is 30 % tall.
    width, height : int
        Figure size in pixels.
    style : str, optional
        physcanvas style preset applied to both axes. If omitted, the one
        chosen with :func:`set_style`.
    hspace : float, default 0.0
        Vertical space between the two pads. 0 gives a shared spine.
    top_title : str, optional
        Title shown above the upper pad.
    """

    def __init__(
        self,
        name: str = "",
        *,
        ratio: float = 0.3,
        width: int = 800,
        height: int = 700,
        style: str | None = None,
        hspace: float = 0.0,
        top_title: str = "",
    ):
        if not 0.0 < ratio < 1.0:
            raise ValueError("ratio must lie strictly between 0 and 1.")

        self._name = name
        self._style = _resolve(style)
        self._rc = None
        load_backend()
        with mpl.rc_context(self._style):
            self._create(ratio, width, height, style, hspace, top_title)

    def _create(self, ratio, width, height, style, hspace, top_title):
        self.figure = plt.figure(
            figsize=(width / 100, height / 100),
            num=self._name or None,
            clear=True,
            layout="none",  # an automatic one would separate the pads
            FigureClass=_SplitFigure,
        )
        self.figure._style = self._style

        # GridSpec: two rows sharing x axis
        gs = self.figure.add_gridspec(
            2, 1,
            height_ratios=[1 - ratio, ratio],
            hspace=hspace,
        )

        ax_top = self.figure.add_subplot(gs[0])
        ax_bot = self.figure.add_subplot(gs[1], sharex=ax_top)
        self.figure._pads = (ax_top, ax_bot)

        # Hide x tick labels on the top pad (shared axis)
        plt.setp(ax_top.get_xticklabels(), visible=False)
        ax_top.tick_params(axis="x", which="both", bottom=False, top=False)

        if top_title:
            ax_top.set_title(top_title)

        # Wrap each axis in a Canvas for the full physcanvas API
        self.top: Canvas = Canvas(ax=ax_top, style=style)
        self.bottom: Canvas = Canvas(ax=ax_bot, style=style)
        self.top.cd()

        # Shared x-title lives on the bottom pad
        self._shared_x_title: str = ""

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self):
        self._rc = _enter_style(self.figure, self._style)
        return self.top, self.bottom

    def __exit__(self, exc_type, exc, tb):
        self.close()
        _exit_style(self.figure, self._rc)

    # ------------------------------------------------------------------
    # Convenience API (mirrors Canvas)
    # ------------------------------------------------------------------

    def x_title(self, text: str) -> "CanvasSplit":
        """Set the x-axis label on the shared (bottom) axis."""
        self.bottom.x_title(text)
        return self

    def save(self, *args, **kwargs) -> "CanvasSplit":
        """Save the whole figure. Accepts same args as Canvas.save."""
        filenames = args[0] if args else []
        if not isinstance(filenames, (list, tuple)):
            filenames = [filenames]
        for fn in filenames:
            self.figure.savefig(fn, **kwargs)
        return self

    def show(self) -> "CanvasSplit":
        _show(self.figure)
        return self

    def tight_layout(self) -> "CanvasSplit":
        with self.top._context():
            self.figure.tight_layout()
        return self

    def close(self) -> None:
        plt.close(self.figure)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def axes(self):
        """Return (ax_top, ax_bottom) tuple."""
        return self.top.axes, self.bottom.axes


__all__ = ["CanvasSplit"]
