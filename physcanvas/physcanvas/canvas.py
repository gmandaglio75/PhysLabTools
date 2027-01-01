"""Canvas abstraction built on Matplotlib."""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib._pylab_helpers import Gcf
from matplotlib.figure import Figure

from .animation import Animation, is_inline, refresh_inline, refresh_window, window
from .legend import Legend
from .graph import Graph, GraphErrors
from .histogram import Hist2DPlot, HistPlot
from .style import _resolve


class _StyledFigure(Figure):
    """Figure drawn with the style of its canvas, without changing the others.

    Matplotlib reads some settings, such as fonts, only when it draws.
    """

    _style = {}

    def _context(self):
        return mpl.rc_context({} if getattr(self, "_in_with", False) else self._style)

    def draw(self, renderer):
        with self._context():
            return super().draw(renderer)

    def savefig(self, *args, **kwargs):
        with self._context():
            return super().savefig(*args, **kwargs)

    def get_tightbbox(self, *args, **kwargs):
        with self._context():
            return super().get_tightbbox(*args, **kwargs)


def _styled(method):
    """Run a method of Canvas with the style of the canvas."""
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._context():
            return method(self, *args, **kwargs)
    return wrapper


def load_backend():
    """Load the Matplotlib backend before using a temporary style.

    Jupyter sets up its plots when the backend is loaded, with the first
    figure. Inside ``rc_context`` those settings would be lost at the end, and
    the following plots would not be displayed.
    """
    plt.draw_if_interactive()


def _reopen(figure):
    """Give a closed figure back to pyplot, as when a figure is unpickled.

    Jupyter closes the figures at the end of each cell; a canvas can then be
    completed in the next one.
    """
    if window(figure) is not None:
        return
    num = max(Gcf.figs, default=0) + 1
    backend = plt._get_backend_mod()
    Gcf._set_new_active_manager(backend.new_figure_manager_given_figure(num, figure))


def active_canvas():
    """Return the canvas where ``Draw`` methods draw, or ``None``.

    It is the last one created or selected with :meth:`Canvas.cd`, as long as
    its figure is open and is the current figure of Matplotlib.
    """
    if not plt.get_fignums():
        return None
    return getattr(plt.gcf(), "_active_canvas", None)


def set_interactive(on: bool = True) -> None:
    """Show each figure as soon as it is drawn, as in ROOT, or stop doing so.

    With ``on=True`` every new canvas and every ``Draw()`` of physanalysis
    opens its window at once, and the prompt stays free; figures already
    created are shown too. With ``on=False`` Matplotlib goes back to showing
    figures only at ``show()``. It is Matplotlib's interactive mode
    (:func:`matplotlib.pyplot.ion`), which is off by default in a terminal.
    In Jupyter it changes nothing: figures are shown at the end of the cell.
    """
    if on:
        plt.ion()
        if plt.get_fignums():
            plt.show(block=False)
    else:
        plt.ioff()


class Canvas:
    """ROOT-inspired plotting canvas wrapping a Matplotlib Axes.

    A new canvas becomes the active one: ``h.Draw()`` of physanalysis draws on
    it, as in ROOT. Use :meth:`cd` to go back to another canvas. The style
    applies only to this canvas; inside a ``with`` block it also applies to
    Matplotlib commands, and the figure is closed at the end.

    Parameters
    ----------
    name : str, optional
        Axes title.
    width, height : int
        Figure size in pixels (ignored when *ax* is supplied).
    style : str, optional
        physcanvas style preset (``"default"``, ``"publication"``,
        ``"lecture"``, ``"root"``, ``"atlas"``, ``"cms"``, ``"minimal"``,
        ``"nab"``). If omitted, the one chosen with :func:`set_style`.
    ax : matplotlib.axes.Axes, optional
        Attach to an existing Axes instead of creating a new figure. The
        canvas becomes active only after :meth:`cd`.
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
        style=None,
        ax=None,
        palette=None,
    ):
        self.name = name
        self._style_name, self._style = style, _resolve(style)
        self._rc = None
        self._owner = ax is None  # of the figure
        self._pads = []
        self._twins = {}
        self._window = None  # opened by update()
        self._animation = None
        if ax is None:
            load_backend()
            with mpl.rc_context(self._style):
                self.figure, self.axes = plt.subplots(
                    figsize=(width / 100, height / 100), FigureClass=_StyledFigure
                )
            self.figure._style = self._style
            self.figure._active_canvas = self
        else:
            self.axes, self.figure = ax, ax.figure

        if name:
            self.title(name)

        # What was drawn on each pad
        self._contents = {self.axes: []}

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

    @property
    def _drawn(self):
        return self._contents[self.axes]

    def _context(self):
        """Style of the canvas; in a ``with`` block it is already in use."""
        return mpl.rc_context(
            {} if getattr(self.figure, "_in_with", False) else self._style
        )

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
    # Active canvas and pads, as in ROOT
    # ------------------------------------------------------------------

    def cd(self, pad=None) -> "Canvas":
        """Make this canvas active, and one of its pads if a number is given.

        Pads are numbered from 1, along the rows. All methods of the canvas
        then apply to that pad: ``c.cd(2).logy()``.
        """
        if pad is not None:
            if not self._pads:
                raise ValueError("This canvas has no pads: use Divide() first.")
            if isinstance(pad, bool) or pad not in range(1, len(self._pads) + 1):
                raise ValueError(f"pad must be a number from 1 to {len(self._pads)}.")
            self.axes = self._pads[pad - 1]
        _reopen(self.figure)
        plt.figure(self.figure)
        self.figure.sca(self.axes)
        self.figure._active_canvas = self
        return self

    @_styled
    def Divide(self, columns, rows=1, *, share=None, labels=False) -> "Canvas":
        """Divide an empty canvas into pads and select the first one.

        The title of the canvas becomes the title of the whole figure.

        Parameters
        ----------
        columns, rows : int
        share : {'x', 'y', 'xy'}, optional
            ``'x'``: the pads of a column have the same x axis, with its
            numbers only under the last one. ``'y'``: the pads of a row have
            the same y axis, with its numbers only on the first one.
        labels : bool, default False
            Write (a), (b), (c)... above the left corner of the pads.
        """
        if share not in (None, "x", "y", "xy"):
            raise ValueError("share must be 'x', 'y' or 'xy'.")
        for n in (columns, rows):
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                raise ValueError("columns and rows must be positive integers.")
        if not self._owner:
            raise RuntimeError("Only a canvas with its own figure can be divided.")
        pads = self._pads or [self.axes]
        if any(ax.has_data() for ax in pads):
            raise RuntimeError("Divide the canvas before drawing on it.")
        title = "" if self._pads else self.axes.get_title()
        for ax in list(self.figure.axes):
            ax.remove()
        self.figure.set_layout_engine("constrained")
        self._pads = list(self.figure.subplots(
            rows, columns, squeeze=False,
            sharex="col" if "x" in (share or "") else False,
            sharey="row" if "y" in (share or "") else False,
        ).ravel())
        if labels:
            for n, ax in enumerate(self._pads):
                # a...z, then aa, ab...
                prefix = chr(96 + n // 26) if n >= 26 else ""
                ax.set_title(f"({prefix}{chr(97 + n % 26)})", loc="left")
        self._contents, self._twins = {ax: [] for ax in self._pads}, {}
        if title:
            self.figure.suptitle(title)
        return self.cd(1)

    @_styled
    def clear(self) -> "Canvas":
        """Remove what was drawn on the current pad.

        Titles, logarithmic scales and grid remain; the ranges become
        automatic again.
        """
        ax = self.axes
        for artist in [*ax.collections, *ax.images]:
            if getattr(artist, "colorbar", None) is not None:
                artist.colorbar.remove()
        for twin in self._twins.pop(ax, []):
            twin.remove()
        for artist in [*ax.lines, *ax.collections, *ax.patches, *ax.images,
                       *ax.texts, *ax.tables, *ax.artists]:
            artist.remove()
        ax.containers.clear()
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        ax.set_prop_cycle(None)
        ax.relim()
        ax.autoscale(True)
        self._drawn.clear()
        return self

    @contextmanager
    def drawing(self, *, replace=False):
        """Context for Matplotlib commands with the style of the canvas.

        It gives the axes of the current pad: ``with c.drawing() as ax:
        ax.plot(x, y)``. With ``replace=True`` the pad is emptied first, if
        something was drawn on it.
        """
        with self._context():
            if replace and self.axes.has_data():
                self.clear()
            yield self.axes

    # ------------------------------------------------------------------
    # Core draw
    # ------------------------------------------------------------------

    @_styled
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

    @_styled
    def graph(self, x, y, **kwargs):
        obj = Graph(x, y, **kwargs)
        self.draw(obj)
        return obj

    @_styled
    def graph_errors(self, x, y, *, xerr=None, yerr=None, **kwargs):
        obj = GraphErrors(x, y, xerr=xerr, yerr=yerr, **kwargs)
        self.draw(obj)
        return obj

    # ------------------------------------------------------------------
    # Axes configuration
    # ------------------------------------------------------------------

    @_styled
    def title(self, text: str) -> "Canvas":
        self.axes.set_title(text)
        return self

    @_styled
    def x_title(self, text: str) -> "Canvas":
        self.axes.set_xlabel(text)
        return self

    @_styled
    def y_title(self, text: str) -> "Canvas":
        self.axes.set_ylabel(text)
        return self

    @_styled
    def x_range(self, lower, upper) -> "Canvas":
        self.axes.set_xlim(lower, upper)
        return self

    @_styled
    def y_range(self, lower, upper) -> "Canvas":
        self.axes.set_ylim(lower, upper)
        return self

    @_styled
    def logx(self, enabled: bool = True) -> "Canvas":
        self.axes.set_xscale("log" if enabled else "linear")
        return self

    @_styled
    def logy(self, enabled: bool = True) -> "Canvas":
        self.axes.set_yscale("log" if enabled else "linear")
        return self

    @_styled
    def grid(self, enabled: bool = True, **kwargs) -> "Canvas":
        self.axes.grid(enabled, **kwargs)
        return self

    @_styled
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

    @_styled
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

    @_styled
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

    @_styled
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
        self._twins.setdefault(self.axes, []).append(ax2)
        return Canvas(ax=ax2, palette=palette, style=self._style_name)

    # ------------------------------------------------------------------
    # Layout and output
    # ------------------------------------------------------------------

    @_styled
    def tight_layout(self) -> "Canvas":
        if not self.figure.get_constrained_layout():  # already arranged
            self.figure.tight_layout()
        return self

    @_styled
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
        """Show the open figures; in Jupyter also a canvas of an earlier cell.

        After :meth:`animate` it shows the animation. A window closed by the
        user during :meth:`update` is not opened again.
        """
        if self._animation is not None and is_inline():
            from IPython.display import display

            display(self._animation)
        elif self._window is None or window(self.figure) is not None:
            _show(self.figure, **kwargs)
        return self

    # ------------------------------------------------------------------
    # Figures that change — NEW in 0.8.0
    # ------------------------------------------------------------------

    def update(self, pause: float = 0.01) -> bool:
        """Show the canvas as it is now and go on, for plots that change.

        It does the work of ``c->Update()`` and ``gSystem->ProcessEvents()``
        in ROOT: the window opens at the first call and is redrawn at the next
        ones. In Jupyter the figure replaces the output of the cell.

        Parameters
        ----------
        pause : float, default 0.01
            Seconds left to the window to react to the mouse, at each call.

        Returns
        -------
        bool
            ``False`` if the window was closed, so that ``while c.update():``
            ends with it. Without a window, as in Jupyter, always ``True``.
        """
        if isinstance(pause, bool) or not 0 <= pause < float("inf"):
            raise ValueError("pause must be a finite, non-negative number of seconds.")
        if is_inline():
            refresh_inline(self.figure, pause)
            return True
        if window(self.figure) is None:
            if self._window is not None:  # closed by the user
                return False
            _reopen(self.figure)
        manager = window(self.figure)
        first, self._window = manager is not self._window, manager
        refresh_window(self.figure, pause, first=first)
        return window(self.figure) is not None

    def animate(self, frame, frames, *, interval: float = 50, repeat: bool = False):
        """Prepare an animation, to be seen with :meth:`show` or saved as a GIF.

        Use it when all the frames are known in advance, and :meth:`update`
        when the data arrive during the drawing.

        Parameters
        ----------
        frame : callable
            ``frame(i)`` changes the canvas. It should depend only on ``i``,
            because showing and saving run it again from the first frame.
        frames : int or sequence
            Number of frames, or the values to give to ``frame``.
        interval : float, default 50
            Milliseconds between two frames.
        repeat : bool, default False
            Start again at the end, in the window. A GIF always does.

        Returns
        -------
        matplotlib.animation.FuncAnimation
            ``save("file.gif")`` writes it to a file.
        """
        if not callable(frame):
            raise TypeError("frame must be a function of the frame number.")
        if not 0 < interval < float("inf"):
            raise ValueError("interval must be a positive number of milliseconds.")
        frames = list(range(frames) if isinstance(frames, int) else frames)
        if not frames:
            raise ValueError("At least one frame is needed.")

        def draw_frame(value):
            with self._context():
                frame(value)
            return []

        self._animation = Animation(self.figure, draw_frame, frames,
                                    interval=interval, repeat=repeat)
        if is_inline():
            plt.close(self.figure)  # only the animation is shown, not a still figure
        return self._animation

    def close(self) -> None:
        plt.close(self.figure)

    def __enter__(self):
        self._rc = _enter_style(self.figure, self._style)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        _exit_style(self.figure, self._rc)


def _show(figure, **kwargs):
    _reopen(figure)
    plt.show(**kwargs)


def _enter_style(figure, style):
    """Use a style for everything, until ``_exit_style``."""
    context = mpl.rc_context(style)
    context.__enter__()
    figure._in_with = True
    return context


def _exit_style(figure, context):
    figure._in_with = False
    context.__exit__(None, None, None)


__all__ = ["Canvas", "active_canvas", "set_interactive"]
