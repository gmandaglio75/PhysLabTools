"""Object and canvas styles for physcanvas 0.2.0."""
from __future__ import annotations
from dataclasses import dataclass, replace

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap


@dataclass(frozen=True)
class Style:
    """Immutable style shared by all drawable objects."""
    color: object | None = None
    alpha: float = 1.0
    line_color: object | None = None
    line_style: str = "-"
    line_width: float = 1.8
    marker_color: object | None = None
    marker: str | None = None
    marker_size: float = 6.0
    fill_color: object | None = None
    fill_alpha: float | None = None
    error_color: object | None = None
    error_line_width: float = 1.0
    capsize: float = 2.0

    def updated(self, **changes):
        return replace(self, **changes)

    def resolved_line_color(self):
        return self.line_color if self.line_color is not None else self.color

    def resolved_marker_color(self):
        return self.marker_color if self.marker_color is not None else self.color

    def resolved_fill_color(self):
        return self.fill_color if self.fill_color is not None else self.color

    def resolved_fill_alpha(self):
        return self.alpha if self.fill_alpha is None else self.fill_alpha

    def resolved_error_color(self):
        if self.error_color is not None:
            return self.error_color
        return self.resolved_marker_color()


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

_PRESETS: dict[str, dict] = {
    "default": {
        "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 13,
        "legend.fontsize": 10, "lines.linewidth": 1.8, "figure.dpi": 100,
    },
    "publication": {
        "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12,
        "legend.fontsize": 10, "lines.linewidth": 1.6,
        "figure.dpi": 120, "savefig.dpi": 300,
    },
    "lecture": {
        "font.size": 14, "axes.labelsize": 16, "axes.titlesize": 17,
        "legend.fontsize": 13, "lines.linewidth": 2.2, "figure.dpi": 110,
    },
    "root": {
        "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 14,
        "axes.linewidth": 1.2, "legend.frameon": False,
        "lines.linewidth": 2.0, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
    },
    # --- NEW in 0.2.0 ---
    "atlas": {
        # ATLAS-inspired: serif labels, ticks inward on all 4 sides, no legend frame
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "axes.linewidth": 1.2,
        "legend.frameon": False,
        "legend.fontsize": 11,
        "lines.linewidth": 2.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 7,
        "ytick.major.size": 7,
        "xtick.minor.size": 4,
        "ytick.minor.size": 4,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "figure.dpi": 100,
        "savefig.dpi": 300,
    },
    "cms": {
        # CMS-inspired: sans-serif, ticks inward, legend frame on
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "axes.linewidth": 1.0,
        "legend.frameon": True,
        "legend.framealpha": 0.8,
        "legend.fontsize": 11,
        "lines.linewidth": 2.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.minor.size": 3,
        "ytick.minor.size": 3,
        "figure.dpi": 100,
        "savefig.dpi": 300,
    },
    "minimal": {
        # Clean: no top/right spines, outward ticks, light grid
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "lines.linewidth": 1.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "figure.dpi": 100,
        "savefig.dpi": 150,
    },
    # --- NEW in 0.7.0 ---
    "nab": {
        # From the rootlogon.C of the Nab collaboration (P. Alonzi): large serif
        # labels, thick frame, ticks inward on all 4 sides, white-to-red colors
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 18,
        "axes.labelsize": 22,
        "axes.titlesize": 20,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 17,
        "legend.frameon": False,
        "axes.linewidth": 1.6,
        "lines.linewidth": 1.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 8,
        "ytick.major.size": 8,
        "xtick.minor.size": 4,
        "ytick.minor.size": 4,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "image.cmap": "nab",
        "figure.figsize": (8, 6),
        # Margins that leave room for the labels; the fixed ones are for CanvasSplit
        "figure.constrained_layout.use": True,
        "figure.subplot.left": 0.15,
        "figure.subplot.right": 0.95,
        "figure.subplot.bottom": 0.14,
        "figure.subplot.top": 0.95,
        "savefig.dpi": 300,
    },
}

# Color map of the same rootlogon.C: white, cyan, blue, green, yellow, red, black
mpl.colormaps.register(LinearSegmentedColormap.from_list("nab", [
    (0.00, (1.00, 1.00, 1.00)), (0.10, (0.00, 0.97, 0.97)),
    (0.25, (0.00, 0.30, 0.97)), (0.45, (0.00, 0.40, 0.00)),
    (0.60, (0.97, 0.97, 0.00)), (0.75, (0.97, 0.00, 0.00)),
    (0.98, (0.10, 0.00, 0.00)), (1.00, (0.10, 0.00, 0.00)),
], N=999), force=True)


def style_preset(name: str) -> dict:
    key = str(name).lower()
    if key not in _PRESETS:
        raise ValueError(
            f"Unknown style preset: {name!r}. "
            f"Available: {list(_PRESETS)}."
        )
    return dict(_PRESETS[key])


def available_styles() -> tuple:
    return tuple(_PRESETS)


# ---------------------------------------------------------------------------
# Style of the session
# ---------------------------------------------------------------------------

_session = style_preset("default")  # of the canvases without a style
_original = {}  # Matplotlib settings replaced by set_style


def set_style(name: str = "default", changes: dict | None = None) -> None:
    """Choose the style of all the following figures, as ``gROOT->SetStyle``.

    It applies to every canvas created without ``style=``, to ``Draw()`` of
    physanalysis and to plain Matplotlib figures. Call it once, at the
    beginning. ``set_style()`` goes back to the initial situation.

    Parameters
    ----------
    name : str, default "default"
        physcanvas style preset. ``"default"`` leaves plain Matplotlib figures
        as they are.
    changes : dict, optional
        Matplotlib settings that replace those of the preset, such as
        ``{"font.size": 20}``.
    """
    global _session
    changes = dict(changes or {})
    session = {**style_preset(name), **changes}
    mpl.RcParams(session)  # fail before changing anything
    mpl.rcParams.update(_original)
    _original.clear()
    shared = changes if str(name).lower() == "default" else session
    _original.update({key: mpl.rcParams[key] for key in shared})
    mpl.rcParams.update(shared)
    _session = session


def _resolve(style):
    """Settings of a canvas: a preset, or the style of the session if ``None``.

    A preset given by name does not inherit from the style of the session.
    """
    if style is None:
        return dict(_session)
    return {**_original, **style_preset(style)}


__all__ = ["Style", "set_style", "style_preset", "available_styles"]
