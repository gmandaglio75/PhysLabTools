"""Drawing shortcuts behind ``Draw``; physcanvas is imported only when used.

As in ROOT, objects are drawn on the active canvas, if there is one.
"""
from __future__ import annotations

from contextlib import contextmanager


def _physcanvas():
    try:
        import physcanvas
    except ImportError as error:
        raise ImportError(
            "Draw() requires physcanvas, the plotting package of PhysLabTools. "
            "Install it from https://github.com/gmandaglio75/PhysLabTools"
        ) from error
    return physcanvas


def _accepts_asymmetric(pc):
    """Whether this physcanvas draws asymmetric errors (from 0.6.0)."""
    try:
        pc.GraphErrors([0.0], [0.0], yerr=[[0.0], [0.0]])
    except ValueError:
        return False
    return True


class _Target:
    """Axes to draw on, with their canvas if there is one."""

    def __init__(self, ax, canvas=None):
        self.ax, self.canvas = ax, canvas

    def draw(self, drawable, option=None):
        if self.canvas is None:
            drawable.draw(self.ax, option)
        else:
            self.canvas.draw(drawable, option)

    def next_color(self, color):
        """A different color for each data set on the same axes, unless given."""
        if color is not None:
            return color
        palette = getattr(self.canvas, "_palette", None)
        if palette is not None:
            return palette.next()
        drawn = getattr(self.ax, "_physanalysis_drawn", 0)
        self.ax._physanalysis_drawn = drawn + 1
        return ["C0", "C1", "C2", "C4", "C5"][drawn % 5]  # C3 is for fits

    def draw_fit(self, pc, function):
        if function is not None:
            self.draw(pc.Function(
                function, function.xmin, function.xmax, parameters=function.parameters,
            ).color("C3"))

    def finish(self, label):
        if label is not None:
            self.ax.legend()
        return self.ax


def _letters(option):
    """The option without ``same``, and whether it was present."""
    option = str(option or "").upper()
    return option.replace("SAME", "").strip(" ,"), "SAME" in option


@contextmanager
def _target(pc, same, ax):
    """Choose where to draw.

    In order: ``ax`` (axes or a canvas); the active canvas, emptied unless
    ``same``; with ``same``, the current axes; otherwise a new figure.
    """
    import matplotlib.pyplot as plt

    canvas, replace = None, False
    if ax is None:
        # physcanvas before 0.4.0 has no active canvas
        canvas = getattr(pc, "active_canvas", lambda: None)()
        replace = not same
    elif hasattr(ax, "drawing"):
        canvas = ax
    if canvas is not None:
        with canvas.drawing(replace=replace) as axes:
            if replace:
                axes._physanalysis_drawn = 0
            yield _Target(axes, canvas)
    elif ax is not None:
        yield _Target(getattr(ax, "axes", ax))
    elif same and plt.get_fignums():
        yield _Target(plt.gca())
    else:
        yield _Target(plt.subplots()[1])


def draw_function(function, option, ax, color, label, n_points):
    pc = _physcanvas()
    function._values()  # fail before opening a figure
    with _target(pc, _letters(option)[1], ax) as target:
        target.draw(pc.Function(
            function, function.xmin, function.xmax, parameters=function.parameters,
            npoints=n_points, label=label,
        ).color(color))
        return target.finish(label)


def draw_histogram(histogram, option, ax, color, label, function):
    pc = _physcanvas()
    option, same = _letters(option)
    errors = "E" in option
    with _target(pc, same, ax) as target:
        color = target.next_color(color)
        if not errors or "H" in option:
            style = "HF" if "F" in option else "H"
            target.draw(
                pc.HistPlot(histogram, label=None if errors else label).color(color), style
            )
        if errors:
            target.draw(
                pc.HistPlot(histogram, label=label).color(color).marker_size(4), "E"
            )
        target.draw_fit(pc, function)
        return target.finish(label)


def draw_graph(graph, option, ax, color, label, function):
    pc = _physcanvas()
    asymmetric = any(e is not None and e.ndim == 2 for e in (graph.xerr, graph.yerr))
    if asymmetric and not _accepts_asymmetric(pc):
        raise ImportError(
            "Drawing asymmetric errors requires physcanvas 0.6.0 or later: "
            "update it with pip install --upgrade ./physcanvas"
        )
    option, same = _letters(option)
    letters = set(option) - set(" ,")
    if not letters <= set("APL"):
        raise ValueError("option must combine 'P' (points), 'L' (line) and 'same'.")
    with _target(pc, same, ax) as target:
        target.draw(
            pc.GraphErrors(
                graph.x, graph.y, xerr=graph.xerr, yerr=graph.yerr, label=label,
            ).color(target.next_color(color)).marker_size(4),
            "".join(sorted(letters & set("PL"))) or "P",
        )
        target.draw_fit(pc, function)
        return target.finish(label)
