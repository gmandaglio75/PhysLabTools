"""Base drawable object."""
from __future__ import annotations
import math
from .style import Style

class Drawable:
    """Base class providing one uniform chainable styling API."""
    def __init__(self, *, label=None, style=None):
        if style is not None and not isinstance(style, Style):
            raise TypeError("style must be a Style instance or None.")
        self.label = label
        self.style = Style() if style is None else style

    def _set_style(self, **changes):
        self.style = self.style.updated(**changes)
        return self

    @staticmethod
    def _finite_nonnegative(value, name):
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")
        return value

    @staticmethod
    def _unit_interval(value, name):
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    def color(self, value):
        return self._set_style(color=value)
    def line_color(self, value):
        return self._set_style(line_color=value)
    def line_style(self, value):
        return self._set_style(line_style=str(value))
    def line_width(self, value):
        return self._set_style(line_width=self._finite_nonnegative(value, "line_width"))
    def marker_color(self, value):
        return self._set_style(marker_color=value)
    def marker_style(self, value):
        return self._set_style(marker=value)
    def marker_size(self, value):
        return self._set_style(marker_size=self._finite_nonnegative(value, "marker_size"))
    def fill_color(self, value):
        return self._set_style(fill_color=value)
    def fill_alpha(self, value):
        return self._set_style(fill_alpha=self._unit_interval(value, "fill_alpha"))
    def error_color(self, value):
        return self._set_style(error_color=value)
    def error_width(self, value):
        return self._set_style(error_line_width=self._finite_nonnegative(value, "error_width"))
    def error_capsize(self, value):
        return self._set_style(capsize=self._finite_nonnegative(value, "error_capsize"))
    def alpha(self, value):
        return self._set_style(alpha=self._unit_interval(value, "alpha"))
    def set_label(self, value):
        self.label = value
        return self
    def draw(self, ax, option=None, **kwargs):
        raise NotImplementedError

__all__ = ["Drawable"]
