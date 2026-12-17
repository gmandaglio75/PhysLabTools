"""Measured points with errors, similar to ROOT's ``TGraphErrors``."""
from __future__ import annotations

import io
import warnings
from pathlib import Path

import numpy as np

from .fit import Fit
from .histogram_fit import _as_function, _check_p0, _FunctionFit


def _symmetric(values, x, name):
    values = np.array(values, dtype=float)
    if values.ndim == 0:
        values = np.full(x.shape, float(values))
    if values.shape != x.shape or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(
            f"{name} must be a number or one value per point, finite and non-negative."
        )
    return values


def _errors(values, low, high, x, name):
    """One value per point, or two rows (low, high) when they differ."""
    if low is not None or high is not None:
        if values is not None:
            raise ValueError(f"Give either {name} or {name}_low and {name}_high.")
        if low is None or high is None:
            raise ValueError(f"{name}_low and {name}_high must be given together.")
        values = [_symmetric(low, x, f"{name}_low"), _symmetric(high, x, f"{name}_high")]
    if values is None:
        return None
    array = np.array(values, dtype=float)
    if array.ndim < 2:
        return _symmetric(array, x, name)
    if array.shape != (2,) + x.shape or not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(
            f"Asymmetric {name} must have two rows (low, high) of one value per "
            "point, finite and non-negative."
        )
    return array[0] if np.array_equal(array[0], array[1]) else array


def _side(errors, row):
    """The low (row 0) or high (row 1) errors, also when they are symmetric."""
    if errors is None or errors.ndim == 1:
        return errors
    return errors[row]


def _read_text(path):
    """The text of a file, from UTF-8 (with or without BOM) or from Windows-1252.

    Excel writes a BOM at the start of a CSV file in UTF-8, and its plain CSV
    format uses Windows-1252.
    """
    data = Path(path).read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


class Graph1D:
    """Points (x, y), with optional errors, joined by straight lines.

    Methods with a capital letter follow the names of ROOT. The points may be
    in any order; where several have the same x, :meth:`Eval`,
    :meth:`Integral` and :meth:`GetRandom` use the mean of their y.

    Parameters
    ----------
    x, y : array-like
        Coordinates of the points.
    yerr, xerr : float or array-like, optional
        Errors (one standard deviation). A number applies to all points.
    yerr_low, yerr_high, xerr_low, xerr_high : float or array-like, optional
        Asymmetric errors, as in ROOT's ``TGraphAsymmErrors``: below and above
        the point, or to its left and right. They are stored in ``yerr`` and
        ``xerr`` as two rows (low, high), the form Matplotlib uses.
    """

    def __init__(
        self, x, y, *, yerr=None, xerr=None,
        yerr_low=None, yerr_high=None, xerr_low=None, xerr_high=None,
    ):
        self.x, self.y = np.array(x, dtype=float), np.array(y, dtype=float)
        if self.x.ndim != 1 or self.x.size == 0 or self.x.shape != self.y.shape:
            raise ValueError("x and y must be one-dimensional, not empty and equally long.")
        if not np.all(np.isfinite(self.x)) or not np.all(np.isfinite(self.y)):
            raise ValueError("x and y must contain finite values.")
        self.yerr = _errors(yerr, yerr_low, yerr_high, self.x, "yerr")
        self.xerr = _errors(xerr, xerr_low, xerr_high, self.x, "xerr")
        self._fitted = None

    @property
    def n_points(self):
        return self.x.size

    @property
    def yerr_low(self):
        """Errors below the points; equal to ``yerr`` if they are symmetric."""
        return _side(self.yerr, 0)

    @property
    def yerr_high(self):
        """Errors above the points; equal to ``yerr`` if they are symmetric."""
        return _side(self.yerr, 1)

    @property
    def xerr_low(self):
        """Errors to the left of the points; equal to ``xerr`` if they are symmetric."""
        return _side(self.xerr, 0)

    @property
    def xerr_high(self):
        """Errors to the right of the points; equal to ``xerr`` if they are symmetric."""
        return _side(self.xerr, 1)

    def __len__(self):
        return self.x.size

    def __repr__(self):
        return (
            f"Graph1D({self.n_points} points, "
            f"x from {self.x.min():g} to {self.x.max():g})"
        )

    def copy(self):
        return Graph1D(self.x, self.y, yerr=self.yerr, xerr=self.xerr)

    @classmethod
    def from_file(
        cls, path, columns=None, *, delimiter=None, decimal=".", skiprows=0, comments="#",
    ):
        """Read the points from a text file in columns, as ROOT's ``TGraphErrors``.

        The columns are read as ``x y``, ``x y ey``, ``x y ex ey`` or, as in
        ``TGraphAsymmErrors``, ``x y exl exh eyl eyh``, depending on how many
        there are. Lines starting with ``comments``
        and blank lines are ignored.

        Parameters
        ----------
        path : str or Path
            The text file.
        columns : sequence of int, optional
            The 2, 3, 4 or 6 columns to use, counted from 0 and given in the
            order above; for example ``(0, 2, 3)`` for x, y and ey. By default
            all columns, which must then be 2, 3, 4 or 6.
        delimiter : str, optional
            The separator, for example ``","`` for a CSV file, or ``";"`` for
            one saved by Excel in Italian. By default any whitespace.
        decimal : str
            The decimal mark: ``","`` for numbers written as ``2,1``.
        skiprows : int
            Lines to skip at the start, for example a header without ``#``.
        comments : str
            The character that starts a comment.
        """
        if columns is not None:
            columns = [int(c) for c in columns]
            if len(columns) not in (2, 3, 4, 6):
                raise ValueError(
                    "columns must list 2, 3, 4 or 6 columns: x y [ey], x y ex ey "
                    "or x y exl exh eyl eyh."
                )
        if decimal not in (".", ","):
            raise ValueError('decimal must be "." or ",".')
        if decimal == "," and delimiter == ",":
            raise ValueError('With decimal="," the delimiter cannot be ",": Excel uses ";".')
        text = _read_text(path)
        if decimal == ",":
            text = text.replace(",", ".")
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "loadtxt: input contained no data")
                data = np.loadtxt(
                    io.StringIO(text), delimiter=delimiter, skiprows=skiprows,
                    comments=comments, usecols=columns, ndmin=2,
                )
        except ValueError as error:
            if decimal == "." and delimiter != "," and "," in str(error):
                raise ValueError(
                    f"{error}. If the numbers are written as 2,1, use decimal=\",\"."
                ) from error
            raise
        if data.shape[0] == 0:
            raise ValueError(f"{path} contains no points.")
        n = data.shape[1]
        if n not in (2, 3, 4, 6):
            raise ValueError(
                f"{path} has {n} columns: expected 2 (x y), 3 (x y ey), 4 (x y ex ey) "
                "or 6 (x y exl exh eyl eyh). Choose them with columns=."
            )
        x, y = data[:, 0], data[:, 1]
        if n == 2:
            return cls(x, y)
        if n == 3:
            return cls(x, y, yerr=data[:, 2])
        if n == 4:
            return cls(x, y, xerr=data[:, 2], yerr=data[:, 3])
        return cls(
            x, y, xerr_low=data[:, 2], xerr_high=data[:, 3],
            yerr_low=data[:, 4], yerr_high=data[:, 5],
        )

    def _curve(self):
        """Points sorted by x, with the mean of y where x is repeated."""
        x, index, n = np.unique(self.x, return_inverse=True, return_counts=True)
        return x, np.bincount(index.ravel(), weights=self.y) / n

    def _snapshot(self):
        return [None if a is None else a.copy() for a in (self.x, self.y, self.yerr, self.xerr)]

    def Fit(self, function, xmin=None, xmax=None, *, p0=None, method="auto"):
        """Fit a function to the points and return the result.

        Parameters
        ----------
        function : FunctionType, Function1D or callable
            For example ``pol1``. A :class:`Function1D` is updated with the
            fitted parameters; its limits and fixed parameters are respected.
            A callable ``f(x, *parameters)`` needs ``p0``.
        xmin, xmax : float, optional
            Use only the points in this range.
        p0 : sequence, optional
            Starting values. Ready-made functions can estimate them.
        method : {'auto', 'chi2', 'odr'}
            ``'chi2'`` uses only the errors on y. ``'odr'`` (orthogonal
            distance regression) uses those on x too. ``'auto'`` chooses
            ``'odr'`` when there are errors on x.

        Returns
        -------
        GraphFit

        Notes
        -----
        Without ``yerr`` all points have the same weight and their error is
        estimated from their scatter around the curve. The chi-square is then
        equal to the degrees of freedom and does not test the function.

        With asymmetric errors each point uses, as in ROOT, the error on the
        side of the curve: the upper one where the curve passes above it.
        """
        fit = GraphFit(self, function, xmin=xmin, xmax=xmax, p0=p0, method=method).run()
        drawn = fit.function.copy()
        drawn.xmin, drawn.xmax = fit.range
        self._fitted = (drawn, self._snapshot())
        return fit

    def Draw(self, option="P", *, ax=None, color=None, label=None, fit=True):
        """Draw the points with their errors and return the Matplotlib axes.

        Options can be combined: ``"P"`` points (default), ``"L"`` line,
        ``"same"`` to add to the current plot. ``"A"`` is accepted as in ROOT,
        but has no effect. The function of the last :meth:`Fit` is also drawn,
        unless ``fit=False`` or the points have changed. Requires
        ``physcanvas``.

        As in ROOT, it is drawn on the active ``physcanvas.Canvas``, replacing
        its content unless ``"same"`` is given. Without one, or without
        ``"same"`` on a Matplotlib figure, a new figure is opened. In a
        terminal, call ``physcanvas.set_interactive(True)`` to see it at once.
        """
        from ._draw import draw_graph

        function = None
        if fit and self._fitted is not None:
            fitted, data = self._fitted
            same = all(
                (a is None and b is None)
                or (a is not None and b is not None and np.array_equal(a, b))
                for a, b in zip(data, self._snapshot())
            )
            function = fitted if same else None
        return draw_graph(self, option, ax, color, label, function)

    def Eval(self, x):
        """Linear interpolation between the points.

        As in ROOT, beyond the first and last points the curve continues with
        the slope of the nearest segment.
        """
        xs, ys = self._curve()
        x = np.asarray(x, dtype=float)
        values = np.interp(x, xs, ys)
        if xs.size > 1:
            first = (ys[1] - ys[0]) / (xs[1] - xs[0])
            last = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            values = np.where(x < xs[0], ys[0] + first * (x - xs[0]), values)
            values = np.where(x > xs[-1], ys[-1] + last * (x - xs[-1]), values)
        return float(values) if np.ndim(values) == 0 else values

    def Interpolate(self, x):
        """Same as :meth:`Eval`."""
        return self.Eval(x)

    def Integral(self, xmin=None, xmax=None):
        """Area between the line through the points and the x axis.

        It is negative where y is negative, and nothing is counted beyond the
        first and last points. ROOT's ``TGraph::Integral`` is different: it
        is the area of the polygon obtained by closing the line.
        """
        xs, ys = self._curve()
        low = xs[0] if xmin is None else float(xmin)
        high = xs[-1] if xmax is None else float(xmax)
        if not high >= low:
            raise ValueError("Require xmin <= xmax.")
        low, high = np.clip([low, high], xs[0], xs[-1])
        x = np.concatenate(([low], xs[(xs > low) & (xs < high)], [high]))
        y = np.interp(x, xs, ys)
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))

    def GetRandom(self, size=None, *, rng=None):
        """Random x values, with the line through the points as density.

        The line does not need to be normalized, but y must not be negative.
        Returns one float, or an array when ``size`` is given. ``rng`` is a
        seed or a ``numpy.random.Generator``; pass a generator to obtain new
        numbers at each call.
        """
        xs, ys = self._curve()
        areas = 0.5 * (ys[1:] + ys[:-1]) * np.diff(xs)
        if np.any(self.y < 0) or not np.sum(areas) > 0:
            raise ValueError("GetRandom requires non-negative y and a positive area.")
        rng = np.random.default_rng(rng)
        i = rng.choice(areas.size, size=size, p=areas / np.sum(areas))
        u = 1.0 - rng.random(size)  # in (0, 1]
        # Inverse of the cumulative of a straight line, stable for equal y
        a, b = ys[i], ys[i + 1]
        t = u * (a + b) / (a + np.sqrt(a**2 + u * (b**2 - a**2)))
        values = xs[i] + t * (xs[i + 1] - xs[i])
        return float(values) if size is None else values


class GraphFit(_FunctionFit):
    """Fit of a function to the points of a :class:`Graph1D`.

    It is a :class:`Fit` with the fitted ``function``, the ``graph`` and the
    ``range`` used.
    """

    def __init__(self, graph, function, *, xmin=None, xmax=None, p0=None, method="auto"):
        low = graph.x.min() if xmin is None else float(xmin)
        high = graph.x.max() if xmax is None else float(xmax)
        if not high > low:
            raise ValueError("Require xmin < xmax.")
        function = _as_function(function, low, high, p0)

        used = (graph.x >= low) & (graph.x <= high)
        x, y = graph.x[used], graph.y[used]
        # Asymmetric errors: (low, high); the fit starts from their mean
        self._y_sides = self._x_sides = None
        if graph.yerr is not None and graph.yerr.ndim == 2:
            self._y_sides = (graph.yerr_low[used], graph.yerr_high[used])
        if graph.xerr is not None and graph.xerr.ndim == 2:
            self._x_sides = (graph.xerr_low[used], graph.xerr_high[used])
        yerr = None if graph.yerr is None else graph.yerr_low[used]
        xerr = None if graph.xerr is None else graph.xerr_low[used]
        if self._y_sides is not None:
            yerr = 0.5 * (self._y_sides[0] + self._y_sides[1])
        if self._x_sides is not None:
            xerr = 0.5 * (self._x_sides[0] + self._x_sides[1])
        if method not in {"auto", "chi2", "odr"}:
            raise ValueError("method must be 'auto', 'chi2' or 'odr'.")
        if method == "auto":
            method = "chi2" if xerr is None or not np.any(xerr > 0) else "odr"
        if method == "chi2":
            xerr = self._x_sides = None
        elif xerr is None or not np.all(xerr > 0) or (
            self._x_sides is not None and not np.all(np.minimum(*self._x_sides) > 0)
        ):
            raise ValueError(
                "A fit with errors on x needs a positive xerr for every point; "
                "use method='chi2' to ignore them."
            )
        elif yerr is None:
            raise ValueError(
                "A fit with errors on x also needs yerr. If the errors on y are "
                "negligible, exchange x and y; use method='chi2' to ignore xerr."
            )
        if yerr is not None and not np.all(yerr > 0):
            raise ValueError("The fit needs a positive yerr for every point.")
        if self._y_sides is not None and not np.all(np.minimum(*self._y_sides) > 0):
            raise ValueError(
                "The fit needs positive asymmetric errors on y, below and above every point."
            )

        n_free = function.n_parameters - len(function.fixed)
        if x.size <= n_free:
            raise ValueError(
                f"At least {n_free + 1} points are needed to fit {n_free} free "
                f"parameters; {x.size} are in the range."
            )

        if p0 is None:
            # A uniform grid, because the estimates assume equal spacing
            grid = np.linspace(x.min(), x.max(), 201)
            curve = np.interp(grid, *Graph1D(x, y)._curve())
            p0 = function._starting_values(
                grid, curve, np.full(grid.size, max((grid[-1] - grid[0]) / 200, 1e-300))
            )
        else:
            p0 = _check_p0(function, p0)

        self.graph = graph
        self.function = function
        self.range = (float(low), float(high))
        super().__init__(
            function, x, y, yerr=yerr, xerr=xerr, p0=p0, bounds=function.bounds,
            method=method, absolute_sigma=yerr is not None,
            parameter_names=function.parameter_names, fixed=function.fixed,
        )

    def run(self, **kwargs):
        """Execute the fit, update ``function`` and return ``self``.

        With asymmetric errors, each point uses the error on the side of the
        curve, as in ROOT: the upper one where the curve passes above it. The
        fit is repeated until these choices no longer change.
        """
        if self._y_sides is None and self._x_sides is None:
            return super().run(**kwargs)
        chosen = None
        for _ in range(50):
            super().run(**kwargs)
            sides = self._sides()
            if chosen is not None and all(
                np.array_equal(a, b) for a, b in zip(sides, chosen) if a is not None
            ):
                return self
            chosen = sides
            above, left = sides
            if above is not None:
                self.yerr = np.where(above, self._y_sides[1], self._y_sides[0])
            if left is not None:
                self.xerr = np.where(left, self._x_sides[0], self._x_sides[1])
        warnings.warn(
            "With asymmetric errors the side of the curve kept changing for some "
            "points; the result uses the last choice.",
            RuntimeWarning, stacklevel=2,
        )
        return self

    def _sides(self):
        """Where the curve passes above each point, and where the error on x
        towards the curve is the left one."""
        curve = self._predict(self.parameters)
        above = curve > self.y
        left = None
        if self._x_sides is not None:
            step = 1e-2 * self.xerr
            slope = (
                np.asarray(self.model(self.x + step, *self.parameters), dtype=float)
                - np.asarray(self.model(self.x - step, *self.parameters), dtype=float)
            )
            # The curve reaches the height of the point on the left when it
            # passes above the point and rises, or below it and falls
            left = above == (slope > 0)
        return (above if self._y_sides is not None else None), left

    def _run_odr(self):
        # Start from the chi-square fit, which also respects the limits
        start = Fit(
            self.model, self.x, self.y, yerr=self.yerr, p0=self.p0, bounds=self.bounds,
            parameter_names=self.parameter_names, fixed=self.function.fixed,
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.p0 = start.run().parameters
        except RuntimeError:  # not converged: keep the original values
            pass
        super()._run_odr()
        lower, upper = self.function.bounds
        outside = (self.parameters < lower) | (self.parameters > upper)
        if np.any(outside):
            names = [n for n, out in zip(self.parameter_names, outside) if out]
            raise RuntimeError(
                f"The fit moved {names} outside their limits, which are not "
                "applied with errors on x. Fix them, or use method='chi2'."
            )

    def _data_errors(self):
        if self.yerr is not None:
            return super()._data_errors()
        # Without errors, the scatter around the curve gives a common one
        residuals = self.y - self._predict(self.parameters)
        n_free = self.y.size - len(self.parameters) + len(self.function.fixed)
        scatter = np.sqrt(np.sum(residuals**2) / n_free)
        return np.full(self.y.shape, scatter if scatter > 0 else 1.0)

    def _report_header(self):
        method = "chi-square"
        if self.method == "odr":
            method = "orthogonal distance regression (errors on x and y)"
        elif self.yerr is None:
            method = (
                "least squares; errors estimated from the scatter of the points,\n"
                "so the chi-square does not test the function"
            )
        if self._y_sides is not None or self._x_sides is not None:
            method += (
                "\nAsymmetric errors: for each point, the one on the side of the "
                "curve, as in ROOT"
            )
        return (
            f"Fit of {self.function.name} from {self.range[0]:g} to "
            f"{self.range[1]:g} ({self.x.size} points)\nMethod: {method}"
        )


__all__ = ["Graph1D", "GraphFit"]
