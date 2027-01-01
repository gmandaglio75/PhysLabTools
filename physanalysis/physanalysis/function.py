"""One-dimensional functions with parameters, similar to ROOT's ``TF1``.

Methods with a capital letter follow the names and the meaning of ROOT.
``gaus``, ``expo``, ``pol0``, ``pol1``, ``pol2``, ``pol3``, ``breit_wigner`` and
``crystal_ball`` are ready-made function types::

    f = gaus(4.5, 5.5)              # a Function1D; h.Fit(f) sets its parameters
    fit = h.Fit(gaus)               # or let the histogram create it
    total = gaus + pol1             # signal plus background
"""
from __future__ import annotations

import inspect

import numpy as np

from .random import GetRandom as _Sampler

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(8)


def _integrate_bins(function, lower, upper):
    """Integrals of ``function`` over many intervals (Gauss-Legendre)."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    half = 0.5 * (upper - lower)
    x = 0.5 * (upper + lower)[:, None] + half[:, None] * _NODES
    return half * (function(x.ravel()).reshape(x.shape) @ _WEIGHTS)


def _parameter_names(model, parameters):
    """Names of the parameters of ``model``, from the model or its signature."""
    names = getattr(model, "parameter_names", None)
    if names is not None:
        return list(names)
    try:
        arguments = list(inspect.signature(model).parameters.values())[1:]
    except (TypeError, ValueError):
        arguments = None
    if arguments is not None and all(
        a.kind in (a.POSITIONAL_ONLY, a.POSITIONAL_OR_KEYWORD) for a in arguments
    ):
        return [a.name for a in arguments]
    if parameters is None:
        raise ValueError(
            "The number of parameters cannot be determined: supply parameters "
            "or parameter_names."
        )
    return [f"p{i}" for i in range(len(parameters))]


def _joined_names(left, right):
    """Names of the parameters of a sum, made unique with the function names."""
    names = list(left.parameter_names) + list(right.parameter_names)
    if len(set(names)) < len(names):
        names = [
            f"{f.name}_{n}" for f in (left, right) for n in f.parameter_names
        ]
    if len(set(names)) < len(names):
        names = [f"{n}_{i}" for i, n in enumerate(names)]
    return names


class _Sum:
    """Pointwise sum of two models, with concatenated parameters."""

    def __init__(self, left, right, n_left):
        self.left, self.right, self.n_left = left, right, n_left
        self.parts = []  # (name, model, parameter names) of each component

    def __call__(self, x, *parameters):
        return np.asarray(self.left(x, *parameters[: self.n_left]), dtype=float) + (
            np.asarray(self.right(x, *parameters[self.n_left:]), dtype=float)
        )


def _parts(function):
    """Components of a function: itself, unless it is a sum."""
    if isinstance(function.model, _Sum):
        return function.model.parts
    return [(function.name, function.model, function.parameter_names)]


class Function1D:
    """A function of x with parameters, defined on an interval.

    Parameters
    ----------
    model : callable
        Called as ``model(x, *parameters)`` with a NumPy array ``x``.
    xmin, xmax : float
        Interval used for drawing, integrals and random numbers.
    parameters : sequence, optional
        Parameter values. They can be set later, or by a fit.
    parameter_names : sequence of str, optional
        By default, the argument names of ``model``.
    name : str, optional

    Attributes
    ----------
    parameters, errors, covariance : numpy.ndarray or None
        ``errors`` and ``covariance`` are set by the ``Fit`` methods.
    """

    def __init__(self, model, xmin, xmax, parameters=None, *,
                 parameter_names=None, name=None):
        if not callable(model):
            raise TypeError("model must be callable as model(x, *parameters).")
        self.model = model
        self.xmin, self.xmax = float(xmin), float(xmax)
        if not np.isfinite([self.xmin, self.xmax]).all() or self.xmax <= self.xmin:
            raise ValueError("Require finite xmin < xmax.")
        self.parameter_names = (
            _parameter_names(model, parameters)
            if parameter_names is None else list(parameter_names)
        )
        self.name = name or getattr(model, "__name__", "function").strip("<>")
        self.covariance = None
        self.parameters = None
        n = len(self.parameter_names)
        self._lower, self._upper = np.full(n, -np.inf), np.full(n, np.inf)
        self._fixed = np.zeros(n, dtype=bool)
        self._guess = None
        if parameters is not None:
            self.SetParameters(*parameters)
        elif n == 0:
            self.parameters = np.empty(0)

    # --- parameters -------------------------------------------------------

    @property
    def n_parameters(self):
        return len(self.parameter_names)

    @property
    def errors(self):
        if self.covariance is None:
            return None
        return np.sqrt(np.diag(self.covariance))

    @property
    def fixed(self):
        """Names of the fixed parameters."""
        return [n for n, fixed in zip(self.parameter_names, self._fixed) if fixed]

    @property
    def bounds(self):
        """Lower and upper limits of the parameters, as two arrays."""
        return self._lower.copy(), self._upper.copy()

    def _index(self, parameter):
        if isinstance(parameter, str):
            if parameter not in self.parameter_names:
                raise ValueError(
                    f"Unknown parameter {parameter!r}; available: {self.parameter_names}."
                )
            return self.parameter_names.index(parameter)
        if not 0 <= parameter < self.n_parameters:
            raise ValueError(f"Parameter index {parameter} is out of range.")
        return int(parameter)

    def SetParameters(self, *values):
        """Set all parameter values."""
        if len(values) == 1 and np.ndim(values[0]) == 1:
            values = values[0]
        values = np.array(values, dtype=float)
        if values.shape != (self.n_parameters,) or not np.all(np.isfinite(values)):
            raise ValueError(
                f"{self.name} needs {self.n_parameters} finite parameters: "
                f"{self.parameter_names}."
            )
        self.parameters, self.covariance = values, None
        return self

    def SetParameter(self, parameter, value):
        """Set one parameter, given by index or name."""
        values = self._values().copy()
        values[self._index(parameter)] = value
        return self.SetParameters(*values)

    def GetParameter(self, parameter):
        return float(self._values()[self._index(parameter)])

    def GetParError(self, parameter):
        """Uncertainty from the last fit."""
        if self.covariance is None:
            raise RuntimeError("No parameter errors: fit the function first.")
        return float(self.errors[self._index(parameter)])

    def FixParameter(self, parameter, value):
        """Keep a parameter constant in fits. The others may still be unset."""
        i = self._index(parameter)
        if not np.isfinite(value):
            raise ValueError("value must be finite.")
        self._fixed[i] = True
        self._lower[i] = self._upper[i] = float(value)
        if self.parameters is not None:
            self.SetParameter(i, value)
        return self

    def ReleaseParameter(self, parameter):
        """Make a parameter free again, without limits."""
        i = self._index(parameter)
        self._fixed[i] = False
        self._lower[i], self._upper[i] = -np.inf, np.inf
        return self

    def SetParLimits(self, parameter, lower, upper):
        """Limit a parameter in fits."""
        if not lower < upper:
            raise ValueError("Require lower < upper; use FixParameter to fix it.")
        i = self._index(parameter)
        self._fixed[i] = False
        self._lower[i], self._upper[i] = float(lower), float(upper)
        return self

    def _values(self):
        if self.parameters is None:
            raise RuntimeError(
                f"The parameters of {self.name} are not set: use SetParameters() "
                "or fit the function."
            )
        return self.parameters

    def _starting_values(self, x, y, widths):
        """Starting point of a fit: current values, or an automatic estimate."""
        if self.parameters is not None:
            values = self.parameters.copy()
        elif self._guess is not None:
            values = np.asarray(self._guess(x, y, widths), dtype=float)
        else:
            raise ValueError(
                f"Starting values are needed to fit {self.name}: supply p0 for "
                f"{self.parameter_names}."
            )
        # As in ROOT, values outside the limits are moved to them. Fixed
        # parameters have equal limits.
        return np.clip(values, self._lower, self._upper)

    # --- evaluation -------------------------------------------------------

    def __call__(self, x, *parameters):
        """Value at x, with the current parameters unless others are given."""
        x = np.asarray(x, dtype=float)
        values = np.asarray(
            self.model(x, *(parameters or self._values())), dtype=float
        )
        return np.broadcast_to(values, x.shape) if values.ndim == 0 else values

    def Eval(self, x):
        """Value at x: a float for a number, an array for an array."""
        values = self(x)
        return float(values) if values.ndim == 0 else np.array(values)

    def Integral(self, xmin=None, xmax=None):
        """Integral between ``xmin`` and ``xmax`` (default: the whole interval).

        For a function fitted to a histogram, divide by the bin width to
        obtain a number of events.
        """
        return self._integral(self._values(), xmin, xmax)

    def IntegralError(self, xmin=None, xmax=None):
        """Uncertainty of :meth:`Integral` from the covariance of the last fit."""
        if self.covariance is None:
            raise RuntimeError("No covariance matrix: fit the function first.")
        gradient = np.zeros(self.n_parameters)
        for i, error in enumerate(self.errors):
            if error > 0:
                shift = np.zeros(self.n_parameters)
                shift[i] = 1e-2 * error
                gradient[i] = (
                    self._integral(self.parameters + shift, xmin, xmax)
                    - self._integral(self.parameters - shift, xmin, xmax)
                ) / (2.0 * shift[i])
        return float(np.sqrt(gradient @ self.covariance @ gradient))

    def _integral(self, parameters, xmin, xmax):
        a = self.xmin if xmin is None else float(xmin)
        b = self.xmax if xmax is None else float(xmax)
        if not np.isfinite([a, b]).all():
            from scipy.integrate import quad
            return float(quad(lambda x: float(self(x, *parameters)), a, b, limit=500)[0])
        edges = np.linspace(a, b, 501)
        return float(np.sum(_integrate_bins(
            lambda x: self(x, *parameters), edges[:-1], edges[1:]
        )))

    def GetCumulative(self, normalize=False):
        """Integral from ``xmin`` to x, as a new :class:`Function1D`.

        With ``normalize=True`` it ends at 1, like a probability.
        """
        edges = np.linspace(self.xmin, self.xmax, 5001)
        values = np.concatenate(
            ([0.0], np.cumsum(_integrate_bins(self, edges[:-1], edges[1:])))
        )
        if normalize:
            if values[-1] == 0:
                raise ValueError("The integral of the function is zero.")
            values = values / values[-1]
        return Function1D(
            lambda x: np.interp(x, edges, values), self.xmin, self.xmax,
            name=f"{self.name}_cumulative",
        )

    def GetRandom(self, size=None, *, xmin=None, xmax=None, rng=None):
        """Random numbers distributed like the function, which must be >= 0.

        Returns one float, or an array when ``size`` is given. ``rng`` is a
        seed or a ``numpy.random.Generator``; pass a generator to obtain new
        numbers at each call.
        """
        sampler = _Sampler(
            self,
            self.xmin if xmin is None else xmin,
            self.xmax if xmax is None else xmax,
            rng=rng,
        )
        return float(sampler.sample(1)[0]) if size is None else sampler.sample(size)

    def Draw(self, option="", *, ax=None, color=None, label=None, n_points=500):
        """Draw the function and return the Matplotlib axes.

        ``"same"`` adds it to the current plot. Requires ``physcanvas``.

        As in ROOT, it is drawn on the active ``physcanvas.Canvas``, replacing
        its content unless ``"same"`` is given. Without one, or without
        ``"same"`` on a Matplotlib figure, a new figure is opened. In a
        terminal, call ``physcanvas.set_interactive(True)`` to see it at once.
        """
        from ._draw import draw_function
        return draw_function(self, option, ax, color, label, n_points)

    # --- algebra and copies -----------------------------------------------

    def copy(self):
        new = Function1D(self.model, self.xmin, self.xmax,
                         parameter_names=self.parameter_names, name=self.name)
        new.parameters = None if self.parameters is None else self.parameters.copy()
        new.covariance = None if self.covariance is None else self.covariance.copy()
        new._lower, new._upper = self.bounds
        new._fixed, new._guess = self._fixed.copy(), self._guess
        return new

    def __add__(self, other):
        """Sum of two functions, on the interval where both are defined."""
        if not isinstance(other, Function1D):
            return NotImplemented
        total = Function1D(
            _Sum(self.model, other.model, self.n_parameters),
            max(self.xmin, other.xmin), min(self.xmax, other.xmax),
            parameter_names=_joined_names(self, other),
            name=f"{self.name}+{other.name}",
        )
        total.model.parts = _parts(self) + _parts(other)
        if self.parameters is not None and other.parameters is not None:
            total.SetParameters(*self.parameters, *other.parameters)
        total._lower = np.concatenate((self._lower, other._lower))
        total._upper = np.concatenate((self._upper, other._upper))
        total._fixed = np.concatenate((self._fixed, other._fixed))
        return total

    def component(self, index):
        """One term of a sum, with its parameters and their covariance.

        ``index`` is its position, or its name if it appears only once. For
        example, the events of the signal in a fit of ``gaus + pol1`` are
        ``fit.function.component("gaus").Integral() / bin_width``.
        """
        parts = _parts(self)
        if isinstance(index, str):
            names = [name for name, _, _ in parts]
            if names.count(index) != 1:
                raise ValueError(f"{index!r} must appear once among {names}.")
            index = names.index(index)
        if not 0 <= index < len(parts):
            raise ValueError(f"Component index {index} is out of range.")
        name, model, parameter_names = parts[index]
        start = sum(len(p[2]) for p in parts[:index])
        own = slice(start, start + len(parameter_names))
        part = Function1D(
            model, self.xmin, self.xmax,
            None if self.parameters is None else self.parameters[own],
            parameter_names=parameter_names, name=name,
        )
        if self.covariance is not None:
            part.covariance = self.covariance[own, own].copy()
        return part

    def __repr__(self):
        if self.parameters is None:
            values = ", ".join(self.parameter_names)
        else:
            values = ", ".join(
                f"{n}={v:.6g}" for n, v in zip(self.parameter_names, self.parameters)
            )
        return f"Function1D({self.name}, [{self.xmin:g}, {self.xmax:g}], {values})"


class FunctionType:
    """A ready-made kind of function, such as :data:`gaus`.

    Call it with an interval to create a :class:`Function1D`, or pass it to
    :meth:`Histogram1D.Fit`, which creates a new function for each fit.
    """

    def __init__(self, name, model, parameter_names, *, guess=None, limits=None, doc=None):
        self.name, self.model = name, model
        self.parameter_names = list(parameter_names)
        self._guess, self._limits = guess, limits or {}
        self.__doc__ = doc or self.__doc__

    def __call__(self, xmin, xmax, parameters=None):
        function = Function1D(self.model, xmin, xmax, parameters,
                              parameter_names=self.parameter_names, name=self.name)
        function._guess = self._guess
        for name, limits in self._limits.items():
            function.SetParLimits(name, *limits)
        return function

    def __add__(self, other):
        if not isinstance(other, FunctionType):
            return NotImplemented
        names = _joined_names(self, other)
        own = [(f, n) for f in (self, other) for n in f.parameter_names]
        model = _Sum(self.model, other.model, len(self.parameter_names))
        model.parts = _parts(self) + _parts(other)
        return FunctionType(
            f"{self.name}+{other.name}",
            model,
            names,
            limits={
                new: f._limits[old]
                for new, (f, old) in zip(names, own) if old in f._limits
            },
        )

    def __repr__(self):
        return f"{self.name}(x; {', '.join(self.parameter_names)})"


# --- models -----------------------------------------------------------------

def _gaus(x, constant, mean, sigma):
    with np.errstate(all="ignore"):
        return constant * np.exp(-0.5 * ((x - mean) / sigma) ** 2)


def _expo(x, constant, slope):
    with np.errstate(over="ignore"):
        return np.exp(constant + slope * x)


def _breit_wigner(x, constant, mean, gamma):
    with np.errstate(all="ignore"):
        return constant / (1.0 + ((x - mean) / (0.5 * gamma)) ** 2)


def _relativistic_breit_wigner(x, constant, mean, gamma):
    with np.errstate(all="ignore"):
        x = np.asarray(x, dtype=float)
        width2 = (mean * gamma) ** 2
        return np.where(x > 0, constant * width2 / ((x**2 - mean**2) ** 2 + width2), 0.0)


def _crystal_ball(x, constant, mean, sigma, alpha, n):
    with np.errstate(all="ignore"):
        t = np.asarray((x - mean) / sigma, dtype=float)
        # Power-law tail, written so that it joins the Gaussian at t = -alpha
        base = np.maximum(1.0 - alpha / n * (alpha + t), 1e-300)
        tail = np.exp(-0.5 * alpha**2 - n * np.log(base))
        return constant * np.where(t > -alpha, np.exp(-0.5 * t**2), tail)


def _polynomial(x, *coefficients):
    return np.polynomial.polynomial.polyval(x, coefficients)


def _exponential_polynomial(x, *coefficients):
    with np.errstate(over="ignore"):
        return np.exp(np.polynomial.polynomial.polyval(x, coefficients))


# --- automatic starting values ------------------------------------------------

def _quantiles(x, y, fractions):
    y = np.clip(y, 0.0, None)
    if not np.sum(y) > 0:
        raise ValueError("Cannot estimate starting values from an empty histogram or "
            "from points without positive y: supply p0.")
    cumulative = np.cumsum(y) - 0.5 * y
    return np.interp(np.asarray(fractions) * np.sum(y), cumulative, x)


def _guess_gaus(x, y, widths):
    # The range containing 68% of the events is less sensitive to tails than
    # the standard deviation.
    low, mean, high = _quantiles(x, y, [0.1587, 0.5, 0.8413])
    sigma = max(0.5 * (high - low), 0.3 * float(np.min(widths)))
    area = float(np.sum(np.clip(y, 0.0, None) * widths))
    return area / (sigma * np.sqrt(2.0 * np.pi)), mean, sigma


def _guess_breit_wigner(x, y, widths):
    low, mean, high = _quantiles(x, y, [0.25, 0.5, 0.75])
    gamma = max(high - low, 0.3 * float(np.min(widths)))
    area = float(np.sum(np.clip(y, 0.0, None) * widths))
    return 2.0 * area / (np.pi * gamma), mean, gamma


def _guess_crystal_ball(x, y, widths):
    _, _, sigma = _guess_gaus(x, y, widths)
    peak = int(np.argmax(y))
    return y[peak], x[peak], sigma, 1.5, 3.0


def _guess_expo(x, y, widths):
    filled = y > 0
    if not np.any(filled):
        raise ValueError("Cannot estimate starting values from an empty histogram or "
            "from points without positive y: supply p0.")
    if np.sum(filled) == 1:
        return np.log(np.mean(np.clip(y, 0.0, None))), 0.0
    slope, constant = np.polyfit(x[filled], np.log(y[filled]), 1, w=np.sqrt(y[filled]))
    return constant, slope


def _guess_polynomial(degree):
    def guess(x, y, widths):
        coefficients = np.zeros(degree + 1)
        if len(x) > degree:
            coefficients = np.polynomial.polynomial.polyfit(x, y, degree)
        if np.any(_polynomial(x, *coefficients) <= 0):  # not usable for counts
            coefficients = np.zeros(degree + 1)
            coefficients[0] = np.mean(y) or 1.0
        return coefficients
    return guess


def _guess_exponential_polynomial(degree):
    def guess(x, y, widths):
        filled = y > 0
        coefficients = np.zeros(degree + 1)
        if np.sum(filled) > degree + 1:
            return np.polynomial.polynomial.polyfit(
                x[filled], np.log(y[filled]), degree, w=np.sqrt(y[filled]))
        line = _guess_expo(x, y, widths)[:degree + 1]
        coefficients[:len(line)] = line
        return coefficients
    return guess


_POSITIVE = (0.0, np.inf)

gaus = FunctionType(
    "gaus", _gaus, ["Constant", "Mean", "Sigma"],
    guess=_guess_gaus, limits={"Sigma": _POSITIVE},
    doc="Gaussian: ``Constant * exp(-((x - Mean) / Sigma)**2 / 2)``, as in ROOT.",
)
expo = FunctionType(
    "expo", _expo, ["Constant", "Slope"], guess=_guess_expo,
    doc="Exponential: ``exp(Constant + Slope * x)``, as in ROOT.",
)
breit_wigner = FunctionType(
    "breit_wigner", _breit_wigner, ["Constant", "Mean", "Gamma"],
    guess=_guess_breit_wigner, limits={"Gamma": _POSITIVE},
    doc="Non-relativistic Breit-Wigner of full width ``Gamma``. ``Constant`` is "
        "the height of the peak (in ROOT's ``breitwigner`` it is the area).",
)
relativistic_breit_wigner = FunctionType(
    "relativistic_breit_wigner", _relativistic_breit_wigner, ["Constant", "Mean", "Gamma"],
    guess=_guess_breit_wigner, limits={"Gamma": _POSITIVE},
    doc="Relativistic Breit-Wigner in the mass x, with constant width: ``Constant * "
        "(Mean * Gamma)**2 / ((x**2 - Mean**2)**2 + (Mean * Gamma)**2)`` for positive x. "
        "``Constant`` is the height of the peak.",
)
crystal_ball = FunctionType(
    "crystal_ball", _crystal_ball, ["Constant", "Mean", "Sigma", "Alpha", "N"],
    guess=_guess_crystal_ball,
    limits={"Sigma": _POSITIVE, "Alpha": (0.0, 20.0), "N": (1.0, 200.0)},
    doc="Crystal Ball: Gaussian of height ``Constant`` with a power-law tail of "
        "exponent ``N`` below ``Mean - Alpha * Sigma``.",
)


def _sigmoid(x, Plateau, Threshold, Width):
    with np.errstate(over="ignore"):
        return Plateau / (1.0 + np.exp(-(np.asarray(x, dtype=float) - Threshold) / Width))


def _crossing(x, y, level):
    """First x where y reaches ``level``, interpolated between two points."""
    above = np.nonzero(y >= level)[0]
    if above.size == 0:
        return None
    i = above[0]
    if i == 0:
        return x[0]
    return x[i - 1] + (level - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1])


def _guess_sigmoid(x, y, widths):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    finite = np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 3:
        raise ValueError("At least 3 points are needed to estimate the starting "
                         "values of sigmoid: supply p0.")
    third = max(1, x.size // 3)
    rising = np.mean(y[-third:]) >= np.mean(y[:third])
    plateau = float(np.percentile(y, 90)) or 1.0
    # Look at the curve as rising: a falling one is its mirror image
    xs, ys = (x, y) if rising else (x[::-1], y[::-1])
    half = _crossing(xs, ys, 0.5 * plateau)
    quarter = _crossing(xs, ys, 0.25 * plateau)
    three_quarters = _crossing(xs, ys, 0.75 * plateau)
    span = x.max() - x.min()
    threshold = half if half is not None else x.mean()
    width = span / 20
    if quarter is not None and three_quarters is not None and three_quarters != quarter:
        width = abs(three_quarters - quarter) / (2 * np.log(3.0))   # logistic: 25% to 75%
    return plateau, threshold, width if rising else -width


def pol(degree):
    """Polynomial ``p0 + p1 * x + ...`` of the given degree, as in ROOT."""
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or degree < 0:
        raise ValueError("degree must be a non-negative integer.")
    return FunctionType(
        f"pol{degree}", _polynomial, [f"p{i}" for i in range(degree + 1)],
        guess=_guess_polynomial(int(degree)),
        doc=f"Polynomial of degree {degree}, as in ROOT.",
    )


def expo_pol(degree):
    """Exponential of a polynomial, ``exp(p0 + p1 * x + ...)``: always positive."""
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or degree < 0:
        raise ValueError("degree must be a non-negative integer.")
    return FunctionType(
        f"expo_pol{degree}", _exponential_polynomial, [f"p{i}" for i in range(degree + 1)],
        guess=_guess_exponential_polynomial(int(degree)),
        doc=f"Exponential of a polynomial of degree {degree}; with degree 1 it is ``expo``.",
    )


pol0, pol1, pol2, pol3 = pol(0), pol(1), pol(2), pol(3)

sigmoid = FunctionType(
    "sigmoid", _sigmoid, ["Plateau", "Threshold", "Width"],
    guess=_guess_sigmoid, limits={"Plateau": _POSITIVE},
    doc="Logistic step: ``Plateau / (1 + exp(-(x - Threshold) / Width))``, which "
        "goes from 0 to ``Plateau``, half way at ``Threshold``, from 25% to 75% "
        "over 2.2 ``Width``; a negative ``Width`` makes it fall. For "
        "efficiencies, as a turn-on curve.",
)

__all__ = [
    "Function1D", "FunctionType", "gaus", "expo", "pol", "pol0", "pol1", "pol2",
    "pol3", "expo_pol", "breit_wigner", "relativistic_breit_wigner", "crystal_ball", "sigmoid",
]
