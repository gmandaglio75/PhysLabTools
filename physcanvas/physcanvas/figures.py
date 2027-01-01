"""Ready-made figure of a fit: data and curve above, pulls below."""
from __future__ import annotations

import numpy as np

from .function import Function
from .graph import GraphErrors
from .histogram import HistPlot
from .primitives import Band, HLine
from .split import CanvasSplit

_LOWER = {"pull": "Pull", "residual": "Data - fit", "ratio": "Data / fit"}


def _components(fit):
    """``(name, callable, parameters)`` of the terms of a fitted sum.

    The peaks and the background of a ``PeakFit``, or the terms of a sum of
    functions such as ``gaus + pol1``. Empty if the curve has a single term.
    """
    parameters = np.asarray(fit.parameters, dtype=float)
    if hasattr(fit, "background_function") and hasattr(fit, "peak"):
        background = fit.background_function()
        found = [("peaks", fit.peak(i)) for i in range(fit.n_peaks)]
        if background is not None:
            found.insert(0, ("background", background))
        found = [(name, f, f.parameters) for name, f in found]
    else:
        function = getattr(fit, "function", None)
        found, start = [], 0
        for name, model, names in getattr(getattr(function, "model", None), "parts", []):
            found.append((name, model, parameters[start:start + len(names)]))
            start += len(names)
    return found if len(found) > 1 else []


def _fit_label(fit, text):
    """Legend entry of the curve, with the chi-square when it tests the fit."""
    # Without errors they are estimated from the scatter: chi2 = ndf always
    if fit.ndf < 1 or (fit.method != "poisson" and fit.yerr is None):
        return text
    return f"{text}: $\\chi^2$/ndf = {fit.chi2:.1f}/{fit.ndf}, p = {fit.p_value:.2g}"


def _draw_data(pad, fit, x_range, label):
    """Draw the data and give x, lower and upper ends of those in ``x_range``."""
    histogram, graph = getattr(fit, "histogram", None), getattr(fit, "graph", None)
    if histogram is not None:
        data = HistPlot(histogram, label=label)
        x, y, errors = histogram.centers, histogram.counts, histogram.errors
    else:
        source = fit if graph is None else graph
        x, y, errors = source.x, source.y, source.yerr
        if errors is None and fit.method == "poisson":
            errors = np.sqrt(y)
        data = GraphErrors(x, y, xerr=source.xerr, yerr=errors, label=label)
    pad.draw(data.color("black").marker_size(4), "E" if histogram is not None else "P")

    low, high = errors if np.ndim(errors) == 2 else (errors, errors)
    seen = (x >= x_range[0]) & (x <= x_range[1])
    return (x[seen], (y - (0.0 if low is None else low))[seen],
            (y + (0.0 if high is None else high))[seen])


def _bottom(fit, lows, highs, logy):
    """Lower end of the y axis."""
    if logy:
        if not np.any(highs > 0):
            raise ValueError("logy needs positive data.")
        positive = lows[lows > 0]
        return 0.5 * (positive.min() if positive.size else highs[highs > 0].min())
    low = lows.min()
    if getattr(fit, "histogram", None) is not None and low >= 0:
        return 0.0
    return low - 0.08 * ((highs.max() - low) or 1.0)


def _add_legend(pad, x, highs, bottom, logy):
    """Put the legend in the corner that needs less room, above the data."""
    ax = pad.axes
    handles, names = ax.get_legend_handles_labels()
    order = sorted(range(len(names)), key=lambda i: not hasattr(handles[i], "has_yerr"))
    handles, names = [handles[i] for i in order], [names[i] for i in order]  # data first
    scale, back = (np.log, np.exp) if logy else (float, float)
    best = None
    for corner in ("upper right", "upper left"):
        box = pad.legend(handles=handles, labels=names, loc=corner).get_window_extent()
        (left, base), (right, _) = ax.transAxes.inverted().transform(box.get_points())
        where = ax.transAxes.inverted().transform(
            ax.transData.transform(np.column_stack((x, np.full(x.size, bottom)))))[:, 0]
        under = highs[(where > left - 0.03) & (where < right + 0.03)]
        top = ax.get_ylim()[1]
        if under.size and under.max() > bottom:
            needed = scale(bottom) + (scale(under.max()) - scale(bottom)) / max(base - 0.05, 0.2)
            top = max(top, back(needed))
        if best is None or top < best[0]:
            best = (top, corner)
    pad.legend(handles=handles, labels=names, loc=best[1])
    pad.y_range(bottom, best[0])


def _draw_lower(pad, fit, lower):
    statistics = fit.statistics
    values, errors, center = statistics.residuals, statistics.data_errors, 0.0
    x = np.asarray(fit.x, dtype=float)
    if lower == "pull":
        values, errors = fit.pulls, None
        for z, shade in ((2, 0.15), (1, 0.25)):
            pad.draw(Band(-z, z, orientation="horizontal").color("gray").fill_alpha(shade))
    elif lower == "ratio":
        used = statistics.expected > 0
        x, expected = x[used], statistics.expected[used]
        values, errors, center = statistics.observed[used] / expected, errors[used] / expected, 1.0
        if not x.size:
            raise ValueError("The ratio needs a positive fitted curve.")
    pad.draw(HLine(center).color("C3"))
    pad.draw(GraphErrors(x, values, yerr=errors).color("black").marker_size(4), "P")
    reach = np.max(np.abs(values - center) + (0.0 if errors is None else errors))
    reach = max(1.15 * reach, 3.5 if lower == "pull" else 0.0) or 1.0
    pad.y_range(center - reach, center + reach)
    pad.y_title(_LOWER[lower])


def fit_figure(fit, *, lower="pull", components=True, x_title="", y_title="",
               labels=None, legend=True, logy=False, **canvas):
    """Draw a fit: data and curve in the upper pad, pulls in the lower one.

    Parameters
    ----------
    fit : fit result
        What ``h.Fit(...)``, ``g.Fit(...)`` and ``PeakFit(...).run()`` of
        physanalysis return, or a ``Fit`` after ``run()``.
    lower : {'pull', 'residual', 'ratio'}
        Lower pad: (data - fit) / error, with bands at 1 and 2 standard
        deviations; data - fit; or data / fit.
    components : bool, default True
        Draw also the terms of a sum: peaks and background of a ``PeakFit``,
        or the functions of ``gaus + pol1``.
    x_title, y_title : str
    labels : dict, optional
        Other names for the legend: the keys are ``"data"``, ``"fit"``,
        ``"background"``, ``"peaks"``, or the name of a function of the sum.
    legend : bool, default True
        It gives the chi-square and the p-value too, except for points without
        errors, where they say nothing about the fit.
    logy : bool, default False
        Logarithmic y axis in the upper pad.
    **canvas
        Options of :class:`CanvasSplit`: ``style``, ``ratio``, ``width``,
        ``height``, ``top_title``...

    Returns
    -------
    CanvasSplit
        Its ``top`` and ``bottom`` pads can be changed or drawn on;
        ``save("fit.pdf")`` saves the figure.

    Notes
    -----
    The x axis covers the range of the fit, and the lower pad shows only the
    fitted data.
    """
    if lower not in _LOWER:
        raise ValueError(f"lower must be one of {sorted(_LOWER)}.")
    if not all(hasattr(fit, name) for name in ("x", "model", "parameters", "statistics")):
        raise TypeError(
            "fit_figure needs the result of a fit, for example fit = h.Fit(gaus); "
            "fit_figure(fit)."
        )
    if fit.statistics is None:
        raise RuntimeError("Call run() on the fit before drawing it.")
    names = {"data": "data", "fit": "fit"}
    terms = _components(fit) if components else []
    names.update({name: name for name, _, _ in terms})
    unknown = set(labels or {}) - set(names)
    if unknown:
        raise ValueError(f"Unknown labels {sorted(unknown)}: use {sorted(names)}.")
    names.update(labels or {})

    low, high = getattr(fit, "range", (np.min(fit.x), np.max(fit.x)))
    margin = 0.0 if getattr(fit, "histogram", None) is not None else 0.04 * (high - low)
    n_points = int(np.clip(10 * np.size(fit.x), 500, 5000))

    figure = CanvasSplit(**canvas)
    try:
        top, bottom = figure.top, figure.bottom
        x, lows, highs = _draw_data(top, fit, (low, high), names["data"])
        colors = {}
        for name, model, parameters in terms:
            first = name not in colors
            color = colors.setdefault(name, ("C0", "C2", "C1", "C4", "C5")[len(colors) % 5])
            top.draw(Function(model, low, high, parameters=parameters, npoints=n_points,
                              label=names[name] if first else None)
                     .color(color).line_style("--"))
        top.draw(Function(getattr(fit, "function", fit.model), low, high,
                          parameters=fit.parameters, npoints=n_points,
                          label=_fit_label(fit, names["fit"])).color("C3"))
        _draw_lower(bottom, fit, lower)

        top.x_range(low - margin, high + margin)
        floor, highest = _bottom(fit, lows, highs, logy), highs.max()
        if logy:
            top.logy()
            top.y_range(floor, highest * (highest / floor) ** 0.08)
        else:
            top.y_range(floor, highest + 0.08 * ((highest - floor) or 1.0))
        if y_title:
            top.y_title(y_title)
        if x_title:
            figure.x_title(x_title)
        figure.figure.align_ylabels(figure.axes)
        if legend:
            _add_legend(top, x, highs, floor, logy)
    except BaseException:
        figure.close()
        raise
    top.cd()
    return figure


__all__ = ["fit_figure"]
