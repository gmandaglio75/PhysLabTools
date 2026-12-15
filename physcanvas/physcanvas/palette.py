"""Color palettes for physcanvas.

Provides ``Palette``: a named, cycling sequence of colors optimized for
physics plots — distinguishable in print, on screen and by colorblind viewers.

Built-in palettes
-----------------
``"okabe_ito"`` (default)
    8-color palette by Okabe & Ito (2008), the standard recommendation for
    colorblind-safe scientific figures.

``"wong"``
    8-color palette by Wong (2011), similar goals to Okabe-Ito with slightly
    different hues.

``"atlas"``
    5 colors used by the ATLAS collaboration for stacked histograms.

``"cms"``
    6 colors used by CMS publications.

``"tab10"``
    Matplotlib's default tab10 — 10 saturated colors, familiar but not
    colorblind-safe.

``"grayscale"``
    5 grays for B&W publications.

Usage::

    from physcanvas import Palette

    p = Palette("okabe_ito")
    c1 = p.next()   # first color
    c2 = p.next()   # second color
    p.reset()       # restart cycle

    # Or index directly
    colors = p[0], p[2], p[5]

    # Assign to a Canvas so draw() cycles automatically
    with Canvas("my plot", palette="okabe_ito") as c:
        c.draw(HistPlot(h1))   # gets p[0]
        c.draw(HistPlot(h2))   # gets p[1]
"""
from __future__ import annotations

import itertools


_PALETTES: dict[str, list[str]] = {
    # Okabe & Ito (2008) — colorblind-safe, 8 colors
    "okabe_ito": [
        "#E69F00",  # orange
        "#56B4E9",  # sky blue
        "#009E73",  # bluish green
        "#F0E442",  # yellow
        "#0072B2",  # blue
        "#D55E00",  # vermillion
        "#CC79A7",  # reddish purple
        "#000000",  # black
    ],
    # Wong (2011) — colorblind-safe, 8 colors
    "wong": [
        "#000000",  # black
        "#E69F00",  # orange
        "#56B4E9",  # sky blue
        "#009E73",  # bluish green
        "#F0E442",  # yellow
        "#0072B2",  # blue
        "#D55E00",  # vermillion
        "#CC79A7",  # reddish purple
    ],
    # ATLAS collaboration palette (5 colors, stacked histograms)
    "atlas": [
        "#0072B2",  # blue
        "#E69F00",  # orange
        "#009E73",  # green
        "#D55E00",  # red-orange
        "#CC79A7",  # purple
    ],
    # CMS collaboration palette (6 colors)
    "cms": [
        "#3182BD",  # blue
        "#E6550D",  # orange
        "#31A354",  # green
        "#756BB1",  # purple
        "#636363",  # gray
        "#E7298A",  # pink
    ],
    # Matplotlib tab10
    "tab10": [
        "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
        "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
    ],
    # Grayscale (5 grays for B&W)
    "grayscale": [
        "#000000",  # black
        "#404040",  # dark gray
        "#808080",  # medium gray
        "#B0B0B0",  # light gray
        "#D8D8D8",  # very light gray
    ],
}


class Palette:
    """A named, cycling sequence of colors.

    Parameters
    ----------
    name : str, default "okabe_ito"
        One of the built-in palette names, or any iterable of color
        strings passed directly as a custom palette.
    shuffle : bool, default False
        Shuffle the colors once at construction (useful for large stacks
        where adjacent colors would otherwise be similar).

    Examples
    --------
    >>> p = Palette()
    >>> p.next()
    '#E69F00'
    >>> p[2]
    '#009E73'
    """

    def __init__(self, name: str = "okabe_ito", *, shuffle: bool = False):
        if isinstance(name, str):
            key = name.lower().replace("-", "_")
            if key not in _PALETTES:
                raise ValueError(
                    f"Unknown palette '{name}'. "
                    f"Available: {list(_PALETTES)}."
                )
            self._colors: list[str] = list(_PALETTES[key])
            self.name = key
        else:
            # Custom iterable of colors
            self._colors = [str(c) for c in name]
            if not self._colors:
                raise ValueError("Custom palette must be non-empty.")
            self.name = "custom"

        if shuffle:
            import random
            random.shuffle(self._colors)

        self._cycle = itertools.cycle(self._colors)
        self._index = 0

    # ------------------------------------------------------------------
    # Iteration
    # ------------------------------------------------------------------

    def next(self) -> str:
        """Return the next color in the cycle."""
        color = next(self._cycle)
        self._index = (self._index + 1) % len(self._colors)
        return color

    def reset(self) -> "Palette":
        """Restart the cycle from the beginning and return self."""
        self._cycle = itertools.cycle(self._colors)
        self._index = 0
        return self

    def __iter__(self):
        return iter(self._colors)

    def __len__(self) -> int:
        return len(self._colors)

    def __getitem__(self, index: int) -> str:
        return self._colors[index % len(self._colors)]

    def __repr__(self) -> str:
        return f"Palette('{self.name}', n={len(self._colors)})"

    # ------------------------------------------------------------------
    # Class-level helpers
    # ------------------------------------------------------------------

    @classmethod
    def available(cls) -> list[str]:
        """Return the names of all built-in palettes."""
        return list(_PALETTES)

    @classmethod
    def colors(cls, name: str) -> list[str]:
        """Return the color list for a named palette."""
        key = name.lower().replace("-", "_")
        if key not in _PALETTES:
            raise ValueError(f"Unknown palette '{name}'.")
        return list(_PALETTES[key])


__all__ = ["Palette"]
