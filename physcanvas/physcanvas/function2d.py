"""2D function drawable for physcanvas.

``Function2D`` evaluates a callable ``f(x, y, *parameters)`` on a regular
grid and draws it as a colour map (``pcolormesh``).  It is the analytical
companion to ``Hist2DPlot``.

Typical usage::

    from physcanvas import Canvas
    from physcanvas.function2d import Function2D

    def breit_wigner_2d(x, y, m0, gamma):
        r2 = (x - m0)**2 + (y - m0)**2
        return 1.0 / (r2 + (gamma / 2)**2)

    with Canvas("2D Breit-Wigner") as c:
        c.draw(
            Function2D(breit_wigner_2d, 0.5, 2.5, 0.5, 2.5,
                       parameters=[1.5, 0.3])
            .colormap("plasma")
            .colorbar_title("Intensity")
        )
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .drawable import Drawable


class Function2D(Drawable):
    """Draw a 2D callable as a colour map.

    Parameters
    ----------
    model : callable
        Called as ``model(X, Y, *parameters)`` where X and Y are 2D
        meshgrid arrays of shape (ny, nx).  Must return an array of the
        same shape.
    xmin, xmax : float
        Range along x.
    ymin, ymax : float
        Range along y.
    parameters : sequence, optional
        Extra positional parameters passed to model after X and Y.
    nx : int, default 300
        Grid points along x.
    ny : int, default 300
        Grid points along y.
    cmap : str, optional
        Matplotlib colormap name. If omitted, the one of the style
        (``"viridis"``, unless the style sets another).
    label : str, optional
    style : Style, optional
    """

    def __init__(
        self,
        model: Callable,
        xmin,
        xmax,
        ymin,
        ymax,
        *,
        parameters=None,
        nx: int = 300,
        ny: int = 300,
        cmap: str | None = None,
        label=None,
        style=None,
    ):
        super().__init__(label=label, style=style)

        if not callable(model):
            raise TypeError("model must be callable.")

        self.model = model
        self.xmin = self._finite(xmin, "xmin")
        self.xmax = self._finite(xmax, "xmax")
        self.ymin = self._finite(ymin, "ymin")
        self.ymax = self._finite(ymax, "ymax")

        if self.xmax <= self.xmin:
            raise ValueError("xmax must be greater than xmin.")
        if self.ymax <= self.ymin:
            raise ValueError("ymax must be greater than ymin.")

        self._parameters = () if parameters is None else tuple(parameters)
        self._nx = self._pos_int(nx, "nx")
        self._ny = self._pos_int(ny, "ny")
        self._cmap = None if cmap is None else str(cmap)
        self._colorbar_label: str | None = None
        self._vmin: float | None = None
        self._vmax: float | None = None
        self._log_scale: bool = False

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _finite(value, name):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")
        return value

    @staticmethod
    def _pos_int(value, name):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 2:
            raise ValueError(f"{name} must be an integer >= 2.")
        return int(value)

    # ------------------------------------------------------------------
    # Chainable configuration
    # ------------------------------------------------------------------

    def colormap(self, name: str) -> "Function2D":
        """Set the Matplotlib colormap name and return self."""
        self._cmap = str(name)
        return self

    def colorbar_title(self, text: str) -> "Function2D":
        """Set the colorbar label and return self."""
        self._colorbar_label = str(text)
        return self

    def clim(self, vmin: float | None, vmax: float | None) -> "Function2D":
        """Set explicit colour limits and return self."""
        self._vmin = None if vmin is None else float(vmin)
        self._vmax = None if vmax is None else float(vmax)
        return self

    def log_scale(self, enabled: bool = True) -> "Function2D":
        """Use a logarithmic colour scale (``LogNorm``) and return self."""
        self._log_scale = bool(enabled)
        return self

    def set_parameters(self, parameters) -> "Function2D":
        """Replace model parameters and return self."""
        self._parameters = tuple(parameters)
        return self

    def resolution(self, nx: int, ny: int) -> "Function2D":
        """Change the grid resolution and return self."""
        self._nx = self._pos_int(nx, "nx")
        self._ny = self._pos_int(ny, "ny")
        return self

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (X, Y, Z) arrays on the sampling grid.

        X and Y are edge arrays; Z has shape (ny, nx).
        """
        xs = np.linspace(self.xmin, self.xmax, self._nx)
        ys = np.linspace(self.ymin, self.ymax, self._ny)
        X, Y = np.meshgrid(xs, ys)  # shape (ny, nx)
        Z = np.asarray(self.model(X, Y, *self._parameters), dtype=float)
        if Z.shape != X.shape:
            raise ValueError(
                f"model returned shape {Z.shape}, expected {X.shape}."
            )
        if not np.all(np.isfinite(Z)):
            raise ValueError("model returned non-finite values.")
        return X, Y, Z

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw(self, ax, option=None, **kwargs):
        """Draw the colour map on *ax*.

        Option string (case-insensitive)
        ---------------------------------
        ``"Z"``  add a colorbar (default)
        ``"C"``  add contour lines on top
        """
        text = "Z" if option is None else str(option).upper()

        X, Y, Z = self.evaluate()

        norm = None
        if self._log_scale:
            from matplotlib.colors import LogNorm
            z_pos = Z[Z > 0]
            vmin = self._vmin or (float(z_pos.min()) if z_pos.size else 1e-10)
            vmax = self._vmax or float(Z.max())
            norm = LogNorm(vmin=vmin, vmax=vmax)

        mesh = ax.pcolormesh(
            X, Y, Z,
            cmap=self._cmap,
            norm=norm,
            vmin=self._vmin if norm is None else None,
            vmax=self._vmax if norm is None else None,
            shading="auto",
            alpha=self.style.alpha,
            **kwargs,
        )

        if "Z" in text:
            colorbar = ax.figure.colorbar(mesh, ax=ax)
            if self._colorbar_label:
                colorbar.set_label(self._colorbar_label)

        if "C" in text:
            ax.contour(X, Y, Z, colors="white", linewidths=0.5, alpha=0.6)

        return mesh


__all__ = ["Function2D"]
