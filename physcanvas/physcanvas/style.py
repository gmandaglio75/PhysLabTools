"""Object and canvas styles for physcanvas 0.2.0."""
from __future__ import annotations
from dataclasses import dataclass, replace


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
}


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


__all__ = ["Style", "style_preset", "available_styles"]
