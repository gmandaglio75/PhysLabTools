"""Statistics box drawable — ROOT TPaveStats equivalent for physcanvas.

``StatsBox`` draws a text box in one corner of the axes showing
per-histogram or per-fit statistics. It is a ``Drawable`` and can be
passed to ``Canvas.draw`` or added manually.

Supported source objects
------------------------
*Histogram-like* (exposes ``.entries``, ``.mean``, ``.std``)
    Shows: Entries, Mean, Std Dev. Add ``"overflow"`` to include flow bins.

*Fit-like* (exposes ``.chi2``, ``.ndf``, ``.p_value``, ``.parameters``,
    ``.errors``)
    Shows: χ²/NDF, p-value, one line per parameter.

Both sources may be combined by passing a dict to ``from_dict``.

Typical usage::

    with Canvas("My histogram") as c:
        c.draw(HistPlot(h))
        c.draw(StatsBox(h))                          # histogram stats
        c.draw(StatsBox(fit, source="fit"))           # fit stats
        c.draw(StatsBox.from_dict({"Entries": 1000,  # custom
                                   "Mean": 3.14}))
"""
from __future__ import annotations

import numpy as np

from .drawable import Drawable


class StatsBox(Drawable):
    """Text box showing histogram or fit statistics.

    Parameters
    ----------
    source : histogram-like, fit-like, or None
        Object to extract statistics from.  Pass ``None`` and use
        :meth:`from_dict` for a fully custom box.
    kind : {"auto", "histogram", "fit"}
        Force the extraction mode.  ``"auto"`` inspects the source.
    position : {"upper right", "upper left", "lower right", "lower left"}
        Corner of the axes where the box is placed (in axes coordinates).
    precision : int, default 4
        Number of significant digits for numeric values.
    parameter_names : list of str, optional
        Names for fit parameters.  Defaults to ``p0, p1, …``.
    label : str, optional
    style : Style, optional
    """

    _POSITIONS = {
        "upper right": (0.98, 0.98, "right", "top"),
        "upper left": (0.02, 0.98, "left", "top"),
        "lower right": (0.98, 0.02, "right", "bottom"),
        "lower left": (0.02, 0.02, "left", "bottom"),
    }

    def __init__(
        self,
        source=None,
        *,
        kind: str = "auto",
        position: str = "upper right",
        precision: int = 4,
        parameter_names=None,
        label=None,
        style=None,
    ):
        super().__init__(label=label, style=style)

        if position not in self._POSITIONS:
            raise ValueError(
                f"position must be one of {list(self._POSITIONS)}."
            )
        if isinstance(precision, bool) or not isinstance(precision, int) or precision < 1:
            raise ValueError("precision must be a positive integer.")

        self._position = position
        self._precision = precision
        self._parameter_names = parameter_names
        self._lines: list[str] = []

        if source is not None:
            self._lines = self._extract(source, kind, parameter_names, precision)

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract(source, kind, parameter_names, precision):
        p = precision
        lines = []

        is_hist = hasattr(source, "entries") and hasattr(source, "mean")
        is_fit = hasattr(source, "chi2") and hasattr(source, "parameters")

        if kind == "auto":
            if is_fit:
                kind = "fit"
            elif is_hist:
                kind = "histogram"
            else:
                raise TypeError(
                    "Cannot auto-detect source type. "
                    "Supply kind='histogram' or kind='fit'."
                )

        if kind == "histogram":
            if not is_hist:
                raise TypeError("Source does not look like a histogram.")
            entries = getattr(source, "entries", None)
            mean = getattr(source, "mean", None)
            std = getattr(source, "std", None)
            sumw = getattr(source, "sumw", None)
            underflow = getattr(source, "underflow", None)
            overflow = getattr(source, "overflow", None)

            if entries is not None:
                lines.append(f"Entries   {int(entries)}")
            if sumw is not None and sumw != entries:
                lines.append(f"Sum w     {sumw:.{p}g}")
            if mean is not None:
                lines.append(f"Mean      {mean:.{p}g}")
            if std is not None:
                lines.append(f"Std Dev   {std:.{p}g}")
            if underflow is not None and float(underflow) != 0:
                lines.append(f"Underflow {float(underflow):.{p}g}")
            if overflow is not None and float(overflow) != 0:
                lines.append(f"Overflow  {float(overflow):.{p}g}")

        elif kind == "fit":
            if not is_fit:
                raise TypeError("Source does not look like a fit result.")

            chi2 = float(source.chi2) if callable(source.chi2) else float(source.chi2)
            ndf = int(source.ndf)
            p_val = float(source.p_value) if callable(source.p_value) else float(source.p_value)

            lines.append(f"χ²/NDF    {chi2:.{p}g} / {ndf}")
            lines.append(f"p-value   {p_val:.{p}g}")

            params = np.asarray(source.parameters)
            errors = getattr(source, "errors", None)
            if errors is not None:
                errors = np.asarray(errors)

            names = parameter_names or [f"p{i}" for i in range(len(params))]
            for i, (name, val) in enumerate(zip(names, params)):
                if errors is not None and i < len(errors):
                    lines.append(f"{name:<8}  {val:.{p}g} ± {errors[i]:.{p}g}")
                else:
                    lines.append(f"{name:<8}  {val:.{p}g}")
        else:
            raise ValueError("kind must be 'auto', 'histogram', or 'fit'.")

        return lines

    # ------------------------------------------------------------------
    # Class-level constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(
        cls,
        data: dict,
        *,
        position: str = "upper right",
        precision: int = 4,
        label=None,
        style=None,
    ) -> "StatsBox":
        """Build a StatsBox from an explicit key → value dict.

        Values are formatted with *precision* significant digits if numeric,
        or as plain strings otherwise.
        """
        box = cls(
            source=None,
            position=position,
            precision=precision,
            label=label,
            style=style,
        )
        p = precision
        for key, val in data.items():
            if isinstance(val, (int, np.integer)):
                box._lines.append(f"{key:<10} {int(val)}")
            elif isinstance(val, float):
                box._lines.append(f"{key:<10} {val:.{p}g}")
            else:
                box._lines.append(f"{key:<10} {val}")
        return box

    # ------------------------------------------------------------------
    # Content helpers
    # ------------------------------------------------------------------

    def add_line(self, text: str) -> "StatsBox":
        """Append a raw text line and return self."""
        self._lines.append(str(text))
        return self

    def clear(self) -> "StatsBox":
        """Remove all lines and return self."""
        self._lines = []
        return self

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw(self, ax, option=None, **kwargs):
        """Draw the stats box as a text annotation on *ax*."""
        if not self._lines:
            return None

        x, y, ha, va = self._POSITIONS[self._position]
        text = "\n".join(self._lines)

        # Default box styling
        bbox_props = dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            edgecolor="gray",
            alpha=0.85,
            linewidth=0.8,
        )
        bbox_props.update(kwargs.pop("bbox", {}))

        artist = ax.text(
            x, y, text,
            transform=ax.transAxes,
            fontsize=kwargs.pop("fontsize", 9),
            verticalalignment=va,
            horizontalalignment=ha,
            family="monospace",
            bbox=bbox_props,
            alpha=self.style.alpha,
            **kwargs,
        )
        return artist


__all__ = ["StatsBox"]
