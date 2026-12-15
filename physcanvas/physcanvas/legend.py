"""Legend abstraction for physcanvas."""

from __future__ import annotations

import math


class Legend:
    """Chainable configuration and optional explicit entries for a legend."""

    def __init__(self):
        self._position = "best"
        self._columns = 1
        self._font_size = None
        self._frame = True
        self._title = None
        self._alpha = None
        self._entries = []

    @staticmethod
    def _positive_int(value, name):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
        return value

    def position(self, value):
        self._position = value
        return self

    def columns(self, value):
        self._columns = self._positive_int(value, "columns")
        return self

    def font_size(self, value):
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("font_size must be finite and positive.")
        self._font_size = value
        return self

    def frame(self, enabled=True):
        self._frame = bool(enabled)
        return self

    def title(self, value):
        self._title = None if value is None else str(value)
        return self

    def alpha(self, value):
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("alpha must lie between 0 and 1.")
        self._alpha = value
        return self

    def add(self, obj, label=None, option=None):
        """Register an explicit legend entry.

        ``obj`` may be a physcanvas drawable or a Matplotlib artist.  For a
        drawable, Canvas resolves the actual artist previously produced by
        ``Canvas.draw``.  ``option`` is stored for future ROOT-like legend
        semantics and does not override Matplotlib's artist representation.
        """
        if label is None:
            label = getattr(obj, "label", None)
        if label is None:
            raise ValueError("legend entry needs a label.")
        self._entries.append((obj, str(label), option))
        return self

    @property
    def entries(self):
        return tuple(self._entries)

    def matplotlib_kwargs(self):
        kwargs = {
            "loc": self._position,
            "ncol": self._columns,
            "frameon": self._frame,
        }
        if self._font_size is not None:
            kwargs["fontsize"] = self._font_size
        if self._title is not None:
            kwargs["title"] = self._title
        if self._alpha is not None:
            kwargs["framealpha"] = self._alpha
        return kwargs


__all__ = ["Legend"]
