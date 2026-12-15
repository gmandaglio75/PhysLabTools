"""Function drawable for physcanvas."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math

import numpy as np

from .drawable import Drawable


class Function(Drawable):
    """Draw a one-dimensional callable over a finite x interval.

    The callable is evaluated as ``model(x, *parameters)``.  A function that
    only accepts ``x`` can be used by leaving ``parameters`` empty.

    Parameters
    ----------
    model : callable
        Function evaluated as ``model(x, *parameters)``.
    xmin, xmax : float
        Finite drawing interval with ``xmax > xmin``.
    parameters : sequence, optional
        Positional parameters passed to ``model``.
    npoints : int, default=500
        Number of points used to sample the curve.
    label : str, optional
        Legend label.
    style : Style, optional
        Common physcanvas object style.
    """

    def __init__(
        self,
        model: Callable,
        xmin,
        xmax,
        *,
        parameters=None,
        npoints=500,
        label=None,
        style=None,
    ):
        super().__init__(label=label, style=style)

        if not callable(model):
            raise TypeError("model must be callable.")

        self.model = model
        self.xmin = self._finite(xmin, "xmin")
        self.xmax = self._finite(xmax, "xmax")

        if self.xmax <= self.xmin:
            raise ValueError("xmax must be greater than xmin.")

        self._parameters = self._prepare_parameters(parameters)
        self._npoints = self._validate_npoints(npoints)

    @staticmethod
    def _finite(value, name):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")
        return value

    @staticmethod
    def _prepare_parameters(parameters):
        if parameters is None:
            return ()

        if isinstance(parameters, np.ndarray):
            if parameters.ndim != 1:
                raise ValueError("parameters must be one-dimensional.")
            return tuple(parameters.tolist())

        if isinstance(parameters, (str, bytes)):
            raise TypeError("parameters must be a sequence, not a string.")

        if not isinstance(parameters, Sequence):
            raise TypeError("parameters must be a sequence or None.")

        return tuple(parameters)

    @staticmethod
    def _validate_npoints(value):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("npoints must be an integer >= 2.")
        value = int(value)
        if value < 2:
            raise ValueError("npoints must be an integer >= 2.")
        return value

    @classmethod
    def from_fit(cls, fit, xmin=None, xmax=None, *, npoints=500, label=None, style=None):
        """Build a Function from a fitted-object interface.

        The object must expose ``model`` and ``parameters``.  If xmin/xmax
        are omitted, the adapter tries to infer them from ``fit.x``.
        physcanvas therefore does not import or depend on physanalysis.
        """
        if not hasattr(fit, "model"):
            raise TypeError("fit must provide a callable 'model' attribute.")
        if not callable(fit.model):
            raise TypeError("fit.model must be callable.")
        if not hasattr(fit, "parameters"):
            raise TypeError("fit must provide a 'parameters' attribute.")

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

        return cls(
            fit.model,
            xmin,
            xmax,
            parameters=np.asarray(fit.parameters).reshape(-1).tolist(),
            npoints=npoints,
            label=label,
            style=style,
        )

    @property
    def parameters(self):
        """Current positional model parameters as an immutable tuple."""
        return self._parameters

    @property
    def n_points(self):
        """Current number of sampling points."""
        return self._npoints

    def set_parameters(self, parameters):
        """Replace model parameters and return ``self``."""
        self._parameters = self._prepare_parameters(parameters)
        return self

    def set_parameter(self, index, value):
        """Replace one positional model parameter and return ``self``."""
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError("parameter index must be an integer.")
        index = int(index)
        if index < 0 or index >= len(self._parameters):
            raise IndexError("parameter index out of range.")
        pars = list(self._parameters)
        pars[index] = value
        self._parameters = tuple(pars)
        return self

    def npoints(self, value):
        """Set the number of curve sampling points and return ``self``."""
        self._npoints = self._validate_npoints(value)
        return self

    def x_range(self, xmin, xmax):
        """Change the function drawing interval and return ``self``."""
        xmin = self._finite(xmin, "xmin")
        xmax = self._finite(xmax, "xmax")
        if xmax <= xmin:
            raise ValueError("xmax must be greater than xmin.")
        self.xmin = xmin
        self.xmax = xmax
        return self

    def evaluate(self, x):
        """Evaluate the wrapped model at scalar or array ``x``."""
        x = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(x)):
            raise ValueError("x must contain only finite values.")

        y = np.asarray(self.model(x, *self._parameters), dtype=float)

        # Scalar-valued callables such as lambda x: 1 are useful and are
        # broadcast over an array x.  Otherwise the result must match x.
        if y.ndim == 0 and x.ndim > 0:
            y = np.full(x.shape, float(y), dtype=float)
        elif y.shape != x.shape:
            raise ValueError("model output must have the same shape as x.")

        if not np.all(np.isfinite(y)):
            raise ValueError("model returned non-finite values.")

        return y

    def sample(self):
        """Return the x/y arrays used to draw the function."""
        x = np.linspace(self.xmin, self.xmax, self._npoints)
        return x, self.evaluate(x)

    def draw(self, ax, option=None, **kwargs):
        """Draw the sampled curve on a Matplotlib Axes."""
        x, y = self.sample()
        return ax.plot(
            x,
            y,
            color=self.style.resolved_line_color(),
            linestyle=self.style.line_style,
            linewidth=self.style.line_width,
            alpha=self.style.alpha,
            label=self.label,
            **kwargs,
        )[0]


__all__ = ["Function"]
