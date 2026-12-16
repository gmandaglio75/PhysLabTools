"""Drawing shortcuts behind ``Draw``; physcanvas is imported only when used."""
from __future__ import annotations


def _physcanvas():
    try:
        import physcanvas
    except ImportError as error:
        raise ImportError(
            "Draw() requires physcanvas, the plotting package of PhysLabTools. "
            "Install it from https://github.com/gmandaglio75/PhysLabTools"
        ) from error
    return physcanvas


def _axes(option, ax):
    """Return the axes to draw on and the option without ``same``."""
    import matplotlib.pyplot as plt

    option = str(option or "").upper()
    same = "SAME" in option
    option = option.replace("SAME", "").strip(" ,")
    if ax is not None:
        return getattr(ax, "axes", ax), option  # Matplotlib axes or a Canvas
    if same and plt.get_fignums():
        return plt.gca(), option
    return plt.subplots()[1], option


def _finish(ax, label):
    if label is not None:
        ax.legend()
    return ax


def draw_function(function, option, ax, color, label, n_points):
    pc = _physcanvas()
    function._values()  # fail before opening a figure
    ax, _ = _axes(option, ax)
    pc.Function(
        function, function.xmin, function.xmax, parameters=function.parameters,
        npoints=n_points, label=label,
    ).color(color).draw(ax)
    return _finish(ax, label)


def _next_color(ax, color):
    """A different color for each data set on the same axes, unless given."""
    if color is None:
        drawn = getattr(ax, "_physanalysis_drawn", 0)
        color = ["C0", "C1", "C2", "C4", "C5"][drawn % 5]  # C3 is for fits
        ax._physanalysis_drawn = drawn + 1
    return color


def _draw_fit(pc, function, ax):
    if function is not None:
        pc.Function(
            function, function.xmin, function.xmax, parameters=function.parameters,
        ).color("C3").draw(ax)


def draw_histogram(histogram, option, ax, color, label, function):
    pc = _physcanvas()
    ax, option = _axes(option, ax)
    color = _next_color(ax, color)
    errors = "E" in option
    if not errors or "H" in option:
        style = "HF" if "F" in option else "H"
        pc.HistPlot(histogram, label=None if errors else label).color(color).draw(ax, style)
    if errors:
        pc.HistPlot(histogram, label=label).color(color).marker_size(4).draw(ax, "E")
    _draw_fit(pc, function, ax)
    return _finish(ax, label)


def draw_graph(graph, option, ax, color, label, function):
    pc = _physcanvas()
    letters = set(str(option or "").upper().replace("SAME", "")) - set(" ,")
    if not letters <= set("APL"):
        raise ValueError("option must combine 'P' (points), 'L' (line) and 'same'.")
    ax, _ = _axes(option, ax)
    pc.GraphErrors(
        graph.x, graph.y, xerr=graph.xerr, yerr=graph.yerr, label=label,
    ).color(_next_color(ax, color)).marker_size(4).draw(
        ax, "".join(sorted(letters & set("PL"))) or "P"
    )
    _draw_fit(pc, function, ax)
    return _finish(ax, label)
