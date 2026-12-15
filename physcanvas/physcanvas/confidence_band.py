"""Confidence-band drawable for physcanvas."""

from __future__ import annotations

import math

import numpy as np

from .drawable import Drawable


class ConfidenceBand(Drawable):
    """Filled uncertainty band around a model curve.

    Parameters
    ----------
    x, lower, upper : array-like, shape (n,)
        Sampling coordinates and lower/upper confidence limits.
    expected : array-like, optional
        Central model curve. Stored for inspection and optional boundary
        drawing, but the object primarily represents the filled interval.
    label : str, optional
        Legend label.
    style : Style, optional
        Shared physcanvas style.
    draw_edges : bool, default=False
        Draw lower and upper boundary curves in addition to the fill.
    """

    def __init__(
        self,
        x,
        lower,
        upper,
        *,
        expected=None,
        label=None,
        style=None,
        draw_edges=False,
    ):
        super().__init__(label=label, style=style)

        self.x = self._vector(x, "x")
        self.lower = self._vector(lower, "lower")
        self.upper = self._vector(upper, "upper")

        if self.lower.shape != self.x.shape or self.upper.shape != self.x.shape:
            raise ValueError("x, lower and upper must have the same shape.")

        if np.any(self.upper < self.lower):
            raise ValueError("upper must be greater than or equal to lower.")

        if expected is None:
            self.expected = None
        else:
            self.expected = self._vector(expected, "expected")
            if self.expected.shape != self.x.shape:
                raise ValueError("expected must have the same shape as x.")

        self.draw_edges = bool(draw_edges)

    @staticmethod
    def _vector(values, name):
        array = np.asarray(values, dtype=float)
        if array.ndim != 1 or array.size < 2:
            raise ValueError(f"{name} must be a one-dimensional array with at least two values.")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values.")
        return array

    @classmethod
    def from_fit(
        cls,
        fit,
        xmin=None,
        xmax=None,
        *,
        confidence_level=0.682689492,
        npoints=500,
        label=None,
        style=None,
        draw_edges=False,
        **confidence_kwargs,
    ):
        """Create a band from a fitted-object interface.

        The fit object must expose ``confidence_band``.  If xmin and xmax are
        omitted, the range is inferred from ``fit.x``.  physcanvas does not
        import or require physanalysis; any compatible object is accepted.
        """
        if not hasattr(fit, "confidence_band") or not callable(fit.confidence_band):
            raise TypeError("fit must provide a callable confidence_band method.")

        if not 0.0 < float(confidence_level) < 1.0:
            raise ValueError("confidence_level must lie strictly between 0 and 1.")

        if isinstance(npoints, bool) or not isinstance(npoints, (int, np.integer)):
            raise ValueError("npoints must be an integer >= 2.")
        npoints = int(npoints)
        if npoints < 2:
            raise ValueError("npoints must be an integer >= 2.")

        if xmin is None or xmax is None:
            if not hasattr(fit, "x"):
                raise ValueError("xmin and xmax are required when fit does not provide x data.")
            xdata = np.asarray(fit.x, dtype=float)
            if xdata.ndim != 1 or xdata.size == 0 or not np.all(np.isfinite(xdata)):
                raise ValueError("fit.x must be a non-empty finite one-dimensional array.")
            if xmin is None:
                xmin = float(np.min(xdata))
            if xmax is None:
                xmax = float(np.max(xdata))

        xmin = float(xmin)
        xmax = float(xmax)
        if not math.isfinite(xmin) or not math.isfinite(xmax):
            raise ValueError("xmin and xmax must be finite.")
        if xmax <= xmin:
            raise ValueError("xmax must be greater than xmin.")

        x = np.linspace(xmin, xmax, npoints)
        returned = fit.confidence_band(
            x=x,
            level=float(confidence_level),
            **confidence_kwargs,
        )

        if not isinstance(returned, (tuple, list)) or len(returned) != 4:
            raise ValueError(
                "fit.confidence_band() must return x, expected, lower and upper."
            )

        x_band, expected, lower, upper = returned
        return cls(
            x_band,
            lower,
            upper,
            expected=expected,
            label=label,
            style=style,
            draw_edges=draw_edges,
        )

    def edges(self, enabled=True):
        """Enable or disable lower/upper boundary curves and return ``self``."""
        self.draw_edges = bool(enabled)
        return self

    def draw(self, ax, option=None, **kwargs):
        """Draw the confidence interval using ``Axes.fill_between``."""
        fill_color = self.style.resolved_fill_color()
        if fill_color is None:
            fill_color = self.style.resolved_line_color()

        polygon = ax.fill_between(
            self.x,
            self.lower,
            self.upper,
            facecolor=fill_color,
            alpha=self.style.resolved_fill_alpha(),
            label=self.label,
            **kwargs,
        )

        if self.draw_edges or (option is not None and "L" in str(option).upper()):
            line_color = self.style.resolved_line_color()
            ax.plot(
                self.x,
                self.lower,
                color=line_color,
                linestyle=self.style.line_style,
                linewidth=self.style.line_width,
                alpha=self.style.alpha,
            )
            ax.plot(
                self.x,
                self.upper,
                color=line_color,
                linestyle=self.style.line_style,
                linewidth=self.style.line_width,
                alpha=self.style.alpha,
            )

        return polygon


__all__ = ["ConfidenceBand"]
