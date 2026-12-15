"""SystematicBandPlot — drawable for physanalysis SystematicBand.

Wraps a ``physanalysis.SystematicBand`` (or any duck-typed equivalent) and
draws the nominal histogram with a hatched systematic uncertainty band
overlaid.

Duck-typing contract
--------------------
The object passed must expose:

- ``_nominal``          — Histogram1D-like (counts, edges)
- ``envelope()``        — returns (h_up, h_down) Histogram1D-like objects
- ``total_errors(...)`` — returns numpy array of per-bin total uncertainties

Typical usage::

    from physanalysis.systematics import SystematicBand
    from physcanvas.syst_band import SystematicBandPlot
    from physcanvas import Canvas, HistPlot

    band = SystematicBand(h_nominal)
    band.add("JES", h_jes_up, h_jes_down)
    band.add("bTag", h_btag_up, h_btag_down)

    with Canvas("Systematic band") as c:
        c.draw(HistPlot(h_nominal).color("black"))
        c.draw(SystematicBandPlot(band))
        c.legend()
"""
from __future__ import annotations

import numpy as np

from .drawable import Drawable


class SystematicBandPlot(Drawable):
    """Hatched systematic uncertainty band overlaid on a histogram.

    Parameters
    ----------
    band : SystematicBand-like
        Must expose ``_nominal``, ``envelope()`` and ``total_errors()``.
    include_stat : bool, default True
        Include statistical uncertainty in the band width.
    hatch : str, default "////"
        Matplotlib hatch pattern for the band fill.
    label : str, optional
        Legend label for the band (default: ``"Syst. unc."``).
    style : Style, optional
    """

    def __init__(
        self,
        band,
        *,
        include_stat: bool = True,
        hatch: str = "////",
        label: str | None = "Syst. unc.",
        style=None,
    ):
        super().__init__(label=label, style=style)

        for attr in ("_nominal", "envelope", "total_errors"):
            if not hasattr(band, attr):
                raise TypeError(
                    f"band must expose '{attr}' "
                    "(pass a physanalysis.SystematicBand object)."
                )

        self.band = band
        self.include_stat = include_stat
        self.hatch = hatch

    def draw(self, ax, option=None, **kwargs):
        """Draw the band as a hatched fill_between region.

        Option string (case-insensitive)
        ---------------------------------
        ``"E"``  also draw error bars on the nominal (binned errors)
        ``"S"``  shade only (no hatch)
        """
        text = "" if option is None else str(option).upper()

        nom = self.band._nominal
        edges = np.asarray(nom.edges, dtype=float)
        centers = (edges[:-1] + edges[1:]) / 2.0
        counts = np.asarray(nom.counts, dtype=float)

        total_err = np.asarray(
            self.band.total_errors(include_stat=self.include_stat),
            dtype=float,
        )

        lower = counts - total_err
        upper = counts + total_err

        color = self.style.resolved_fill_color() or "gray"
        hatch = None if "S" in text else self.hatch

        artist = ax.fill_between(
            centers,
            lower,
            upper,
            step="mid",
            facecolor=color,
            edgecolor=color,
            hatch=hatch,
            alpha=self.style.resolved_fill_alpha() if hatch is None else 0.0,
            linewidth=0.0,
            label=self.label,
            **kwargs,
        )

        if "E" in text:
            ax.errorbar(
                centers,
                counts,
                yerr=total_err,
                fmt="none",
                ecolor=self.style.resolved_error_color() or "black",
                elinewidth=self.style.error_line_width,
                capsize=self.style.capsize,
            )

        return artist


__all__ = ["SystematicBandPlot"]
