"""Graph and GraphErrors drawables."""
from __future__ import annotations
import numpy as np
from .drawable import Drawable

class Graph(Drawable):
    def __init__(self, x, y, *, label=None, style=None):
        super().__init__(label=label, style=style)
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        if self.x.ndim != 1 or self.y.ndim != 1 or self.x.shape != self.y.shape:
            raise ValueError("x and y must be one-dimensional arrays with the same shape.")
        if not np.all(np.isfinite(self.x)) or not np.all(np.isfinite(self.y)):
            raise ValueError("x and y must contain finite values.")

    @staticmethod
    def _parse_option(option, default="LP"):
        text = default if option is None else str(option).upper()
        return "L" in text, "P" in text

    def draw(self, ax, option=None, **kwargs):
        line, points = self._parse_option(option)
        return ax.plot(
            self.x, self.y,
            color=self.style.resolved_line_color(),
            linestyle=self.style.line_style if line else "None",
            linewidth=self.style.line_width,
            marker=self.style.marker or ("o" if points else None),
            markerfacecolor=self.style.resolved_marker_color(),
            markeredgecolor=self.style.resolved_marker_color(),
            markersize=self.style.marker_size,
            alpha=self.style.alpha,
            label=self.label,
            **kwargs,
        )[0]

class GraphErrors(Graph):
    """Points with error bars, as ROOT's ``TGraphErrors`` and ``TGraphAsymmErrors``.

    ``xerr`` and ``yerr`` are a number, one value per point, or two rows
    ``(low, high)`` for asymmetric errors, as in Matplotlib.
    """

    def __init__(self, x, y, *, xerr=None, yerr=None, label=None, style=None):
        super().__init__(x, y, label=label, style=style)
        self.xerr = self._validate_error(xerr, "xerr")
        self.yerr = self._validate_error(yerr, "yerr")

    def _validate_error(self, values, name):
        if values is None:
            return None
        array = np.asarray(values, dtype=float)
        if array.ndim == 0:
            if array < 0 or not np.isfinite(array):
                raise ValueError(f"{name} must be finite and non-negative.")
            return float(array)
        # One value per point, or two rows (low, high) for asymmetric errors
        shapes = (self.x.shape, (2,) + self.x.shape)
        if array.shape not in shapes or np.any(array < 0) or not np.all(np.isfinite(array)):
            raise ValueError(
                f"{name} must be finite, non-negative and match x and y: one value "
                "per point, or two rows (low, high) for asymmetric errors."
            )
        return array

    def draw(self, ax, option=None, **kwargs):
        line, points = self._parse_option(option, default="P")
        return ax.errorbar(
            self.x, self.y, xerr=self.xerr, yerr=self.yerr,
            color=self.style.resolved_line_color(),
            ecolor=self.style.resolved_error_color(),
            linestyle=self.style.line_style if line else "None",
            linewidth=self.style.line_width,
            elinewidth=self.style.error_line_width,
            marker=self.style.marker or ("o" if points else None),
            markerfacecolor=self.style.resolved_marker_color(),
            markeredgecolor=self.style.resolved_marker_color(),
            markersize=self.style.marker_size,
            capsize=self.style.capsize,
            alpha=self.style.alpha,
            label=self.label,
            **kwargs,
        )

__all__ = ["Graph", "GraphErrors"]
