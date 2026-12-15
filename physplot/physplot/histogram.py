"""Histogram plotting adapters."""
from __future__ import annotations
import numpy as np
from .drawable import Drawable

class HistPlot(Drawable):
    def __init__(self, histogram, *, label=None, style=None):
        super().__init__(label=label, style=style)
        for name in ("counts", "edges"):
            if not hasattr(histogram, name):
                raise TypeError(f"histogram must provide {name!r}.")
        self.histogram = histogram

    def draw(self, ax, option=None, **kwargs):
        text = "H" if option is None else str(option).upper()
        h = self.histogram
        if "E" in text:
            errors = np.asarray(getattr(h, "errors", np.sqrt(np.clip(h.counts, 0, None))))
            return ax.errorbar(
                h.centers, h.counts, yerr=errors,
                color=self.style.resolved_line_color(),
                ecolor=self.style.resolved_error_color(),
                linestyle="None" if "L" not in text else self.style.line_style,
                linewidth=self.style.line_width,
                elinewidth=self.style.error_line_width,
                marker=self.style.marker or "o",
                markerfacecolor=self.style.resolved_marker_color(),
                markeredgecolor=self.style.resolved_marker_color(),
                markersize=self.style.marker_size,
                capsize=self.style.capsize,
                alpha=self.style.alpha,
                label=self.label,
                **kwargs,
            )
        return ax.stairs(
            h.counts, h.edges,
            color=self.style.resolved_line_color(),
            linestyle=self.style.line_style,
            linewidth=self.style.line_width,
            alpha=self.style.resolved_fill_alpha() if "F" in text else self.style.alpha,
            label=self.label,
            fill="F" in text,
            facecolor=self.style.resolved_fill_color() if "F" in text else None,
            **kwargs,
        )

class Hist2DPlot(Drawable):
    def __init__(self, histogram, *, label=None, style=None, cmap="viridis"):
        super().__init__(label=label, style=style)
        for name in ("counts", "xedges", "yedges"):
            if not hasattr(histogram, name):
                raise TypeError(f"histogram must provide {name!r}.")
        self.histogram = histogram
        self.cmap = cmap
        self.colorbar_label = None
    def colormap(self, name):
        self.cmap = name
        return self
    def colorbar_title(self, text):
        self.colorbar_label = text
        return self
    def draw(self, ax, option=None, **kwargs):
        h = self.histogram
        mesh = ax.pcolormesh(h.xedges, h.yedges, np.asarray(h.counts).T,
                             cmap=self.cmap, shading="auto", alpha=self.style.alpha, **kwargs)
        if option is None or "Z" in str(option).upper():
            colorbar = ax.figure.colorbar(mesh, ax=ax)
            if self.colorbar_label:
                colorbar.set_label(self.colorbar_label)
        return mesh

__all__ = ["HistPlot", "Hist2DPlot"]
