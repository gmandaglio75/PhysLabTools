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


def draw_histogram(histogram, option, ax, color, label, function):
    pc = _physcanvas()
    ax, option = _axes(option, ax)
    if color is None:  # a different color for each histogram on the same axes
        drawn = getattr(ax, "_physanalysis_histograms", 0)
        color = ["C0", "C1", "C2", "C4", "C5"][drawn % 5]  # C3 is for fits
        ax._physanalysis_histograms = drawn + 1
    errors = "E" in option
    if not errors or "H" in option:
        style = "HF" if "F" in option else "H"
        pc.HistPlot(histogram, label=None if errors else label).color(color).draw(ax, style)
    if errors:
        pc.HistPlot(histogram, label=label).color(color).marker_size(4).draw(ax, "E")
    if function is not None:
        pc.Function(
            function, function.xmin, function.xmax, parameters=function.parameters,
        ).color("C3").draw(ax)
    return _finish(ax, label)
