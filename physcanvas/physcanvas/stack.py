"""Stacked histogram drawable — THStack equivalent for physcanvas.

``HistStack`` draws N histograms as filled, stacked bars.
Each component is drawn on top of the cumulative sum of those below it,
with its own color and label for the legend.

Typical usage::

    from physcanvas import Canvas, HistStack
    from physcanvas.palette import Palette

    p = Palette("atlas")

    stack = (
        HistStack()
        .add(h_signal,     label="Signal",     color=p.next())
        .add(h_bkg_ttbar,  label="t#bar{t}",   color=p.next())
        .add(h_bkg_wjets,  label="W+jets",     color=p.next())
    )

    with Canvas("Stack example") as c:
        c.draw(stack)
        c.legend()
"""
from __future__ import annotations

import numpy as np

from .drawable import Drawable
from .style import Style


class HistStack(Drawable):
    """Stack of filled histograms.

    Components are added bottom-to-top with :meth:`add`.  All histograms
    must share identical bin edges.  The stack does **not** own the
    histograms: they are referenced, not copied.

    Parameters
    ----------
    label : str, optional
        Label for the whole stack in the legend (rarely needed; prefer
        per-component labels).
    style : Style, optional
        Base style applied when a component has no color of its own.
    """

    def __init__(self, *, label=None, style=None):
        super().__init__(label=label, style=style)
        self._components: list[tuple] = []
        # list of (histogram, label_str, color)

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def add(self, histogram, *, label: str | None = None, color=None):
        """Append a histogram component to the top of the stack.

        Parameters
        ----------
        histogram : Histogram1D-like
            Must expose ``.counts``, ``.edges``.
        label : str, optional
            Legend label for this component.
        color : color, optional
            Fill color. If omitted the component is drawn without an
            explicit color (Matplotlib chooses from the cycle).

        Returns
        -------
        self
        """
        for attr in ("counts", "edges"):
            if not hasattr(histogram, attr):
                raise TypeError(
                    f"histogram must expose '{attr}'."
                )
        if self._components:
            ref_edges = self._components[0][0].edges
            if not np.array_equal(
                np.asarray(histogram.edges),
                np.asarray(ref_edges),
            ):
                raise ValueError(
                    "All histograms in a HistStack must have identical bin edges."
                )
        self._components.append((histogram, label, color))
        return self

    def __len__(self) -> int:
        return len(self._components)

    def __bool__(self) -> bool:
        return bool(self._components)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def edges(self):
        """Bin edges (from the first component)."""
        if not self._components:
            raise RuntimeError("HistStack is empty.")
        return np.asarray(self._components[0][0].edges, dtype=float)

    @property
    def total(self) -> np.ndarray:
        """Sum of all component counts (top of the stack)."""
        if not self._components:
            raise RuntimeError("HistStack is empty.")
        return sum(
            np.asarray(h.counts, dtype=float)
            for h, _, _ in self._components
        )

    @property
    def total_errors(self) -> np.ndarray:
        """Quadratic sum of errors across all components."""
        if not self._components:
            raise RuntimeError("HistStack is empty.")
        sumw2 = sum(
            np.asarray(
                getattr(h, "sumw2", np.abs(np.asarray(h.counts, dtype=float))),
                dtype=float,
            )
            for h, _, _ in self._components
        )
        return np.sqrt(sumw2)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw(self, ax, option=None, **kwargs):
        """Draw the stacked histograms on *ax*.

        Option string (case-insensitive)
        ---------------------------------
        ``"E"``  draw error bars on top of the total stack
        ``"L"``  draw step lines around each layer (no fill)
        ``"F"``  fill (default)

        Returns
        -------
        list
            Matplotlib Polygon / Line artists, one per component.
        """
        if not self._components:
            raise RuntimeError("Cannot draw an empty HistStack.")

        text = "" if option is None else str(option).upper()
        fill = "L" not in text

        edges = self.edges
        cumulative = np.zeros(len(edges) - 1, dtype=float)
        artists = []

        for histogram, lbl, color in self._components:
            counts = np.asarray(histogram.counts, dtype=float)
            bottom = cumulative.copy()
            top = cumulative + counts

            if fill:
                poly = ax.stairs(
                    top,
                    edges,
                    baseline=bottom,
                    fill=True,
                    facecolor=color,
                    edgecolor=color if color else None,
                    linewidth=0.5,
                    alpha=self.style.resolved_fill_alpha(),
                    label=lbl,
                    **kwargs,
                )
            else:
                poly = ax.stairs(
                    top,
                    edges,
                    baseline=bottom,
                    fill=False,
                    color=color,
                    linewidth=self.style.line_width,
                    alpha=self.style.alpha,
                    label=lbl,
                    **kwargs,
                )

            artists.append(poly)
            cumulative = top

        # Optional total error bar on the full stack
        if "E" in text:
            centers = (edges[:-1] + edges[1:]) / 2.0
            ax.errorbar(
                centers,
                cumulative,
                yerr=self.total_errors,
                fmt="none",
                ecolor="black",
                elinewidth=1.0,
                capsize=2,
            )

        return artists


__all__ = ["HistStack"]
