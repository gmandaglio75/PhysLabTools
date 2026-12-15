"""Efficiency drawable for physcanvas — EffPlot.

Wraps a physanalysis ``Efficiency`` object (or any duck-typed equivalent)
and draws it as an asymmetric error-bar plot.

Duck-typing contract
--------------------
The object passed to ``EffPlot`` must expose:

- ``values``    — efficiency per bin (NaN where undefined)
- ``lower``     — absolute lower CI edge
- ``upper``     — absolute upper CI edge
- ``errors_lo`` — asymmetric lower error  (efficiency - lower)
- ``errors_hi`` — asymmetric upper error  (upper - efficiency)
- ``centers``   — bin centers (optional; falls back to ``edges``)
- ``edges``     — bin edges   (optional; fallback for x positions)

If neither ``centers`` nor ``edges`` are present, an explicit ``x``
array must be passed at construction time.

Typical usage::

    from physanalysis import Efficiency
    from physcanvas import Canvas
    from physcanvas.efficiency import EffPlot

    eff = Efficiency(h_passed, h_total, method="wilson")

    with Canvas("Trigger efficiency") as c:
        c.draw(EffPlot(eff).color("steelblue").marker_style("o"))
        c.x_title("p_T  [GeV]")
        c.y_title("Efficiency")
        c.y_range(0, 1.1)
"""
from __future__ import annotations

import numpy as np

from .drawable import Drawable


class EffPlot(Drawable):
    """Drawable for a binned efficiency with asymmetric error bars.

    Parameters
    ----------
    efficiency : Efficiency-like
        Object exposing ``values``, ``errors_lo``, ``errors_hi``,
        and either ``centers`` or ``edges``.
    x : array-like, optional
        Explicit x positions (bin centers).  Overrides ``efficiency.centers``.
    label : str, optional
    style : Style, optional
    """

    def __init__(self, efficiency, *, x=None, label=None, style=None):
        super().__init__(label=label, style=style)

        for attr in ("values", "errors_lo", "errors_hi"):
            if not hasattr(efficiency, attr):
                raise TypeError(
                    f"efficiency must expose '{attr}'."
                )

        self.efficiency = efficiency

        if x is not None:
            self._x = np.asarray(x, dtype=float)
        elif hasattr(efficiency, "centers") and efficiency.centers is not None:
            self._x = np.asarray(efficiency.centers, dtype=float)
        elif hasattr(efficiency, "edges"):
            edges = np.asarray(efficiency.edges, dtype=float)
            self._x = (edges[:-1] + edges[1:]) / 2.0
        else:
            raise ValueError(
                "Provide explicit x, or an efficiency with centers or edges."
            )

    # ------------------------------------------------------------------
    # Quick getters
    # ------------------------------------------------------------------

    @property
    def values(self) -> np.ndarray:
        return np.asarray(self.efficiency.values, dtype=float)

    @property
    def errors_lo(self) -> np.ndarray:
        return np.asarray(self.efficiency.errors_lo, dtype=float)

    @property
    def errors_hi(self) -> np.ndarray:
        return np.asarray(self.efficiency.errors_hi, dtype=float)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw(self, ax, option=None, **kwargs):
        """Draw the efficiency as asymmetric error bars.

        Option string (case-insensitive)
        ---------------------------------
        ``"P"``  markers (default)
        ``"L"``  connect points with a line
        ``"B"``  draw a horizontal reference line at y=1
        """
        text = "P" if option is None else str(option).upper()

        color = self.style.resolved_line_color()
        marker = self.style.marker or "o"
        linestyle = self.style.line_style if "L" in text else "None"

        artist = ax.errorbar(
            self._x,
            self.values,
            yerr=[self.errors_lo, self.errors_hi],
            fmt=marker if "P" in text else "none",
            color=color,
            ecolor=self.style.resolved_error_color() or color,
            linestyle=linestyle,
            linewidth=self.style.line_width,
            elinewidth=self.style.error_line_width,
            markersize=self.style.marker_size,
            capsize=self.style.capsize,
            alpha=self.style.alpha,
            label=self.label,
            **kwargs,
        )

        if "B" in text:
            ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)

        return artist


__all__ = ["EffPlot"]
