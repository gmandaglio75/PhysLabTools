"""Binned and unbinned fitting.

Classes
-------
FitStatistics
    Statistical diagnostics for a completed binned fit (unchanged from 0.2.0,
    plus a ``summary`` convenience method).
Fit
    Binned nonlinear fit: chi-square (curve_fit), Poisson likelihood for
    counts, or orthogonal distance regression (odrpack or scipy.odr).
UnbinnedFit
    Unbinned maximum-likelihood fit via scipy.optimize.minimize.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import chi2 as chi2_distribution
from scipy.stats import norm

# np.trapezoid was added in NumPy 2.0; older versions call it np.trapz.
_trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


# ---------------------------------------------------------------------------
# FitStatistics — unchanged public API, minor internal clean-up
# ---------------------------------------------------------------------------

class FitStatistics:
    """Evaluate a fitted model and propagate parameter covariance.

    Parameters
    ----------
    x : array-like
        Independent-variable values passed to ``model``.
    observed : array-like, shape (n,)
        Measured dependent-variable values.
    model : callable
        Function called as ``model(x, *parameters)``.
    parameters : array-like, shape (p,)
        Fitted parameter values.
    n_parameters : int, optional
        Number of fitted/free parameters used for the degrees of freedom.
        Defaults to ``len(parameters)``.
    data_errors : array-like, optional
        Standard deviations of uncorrelated observations.
    data_covariance : array-like, shape (n, n), optional
        Full covariance matrix of the observations.
    parameter_covariance : array-like, shape (p, p), optional
        Covariance matrix of the fitted parameters.
    jacobian : array-like or callable, optional
        Jacobian with shape (n, p), or a callable returning it.
    relative_step : float, default sqrt(machine epsilon)
        Relative finite-difference step.
    absolute_step : float, default 0
        Minimum absolute finite-difference step.
    """

    def __init__(
        self,
        x,
        observed,
        model,
        parameters,
        *,
        n_parameters=None,
        data_errors=None,
        data_covariance=None,
        parameter_covariance=None,
        jacobian=None,
        relative_step=None,
        absolute_step=0.0,
    ):
        self.x = np.asarray(x, dtype=float)
        self.observed = self._as_vector(observed, "observed")
        self.model = model
        self.parameters = self._as_vector(parameters, "parameters")

        if not callable(model):
            raise TypeError("model must be callable as model(x, *parameters).")
        if not np.all(np.isfinite(self.x)):
            raise ValueError("x contains non-finite values.")

        self.expected = self._evaluate_model(self.parameters)
        self._n_points = self.observed.size
        self._n_model_parameters = self.parameters.size

        if n_parameters is None:
            n_parameters = self._n_model_parameters
        if (
            isinstance(n_parameters, bool)
            or not isinstance(n_parameters, (int, np.integer))
            or n_parameters < 0
        ):
            raise ValueError("n_parameters must be a non-negative integer.")
        self.n_parameters = int(n_parameters)
        if self.ndf <= 0:
            raise ValueError("The number of degrees of freedom must be positive.")

        if data_errors is not None and data_covariance is not None:
            raise ValueError("Supply either data_errors or data_covariance, not both.")
        if data_errors is None and data_covariance is None:
            raise ValueError("data_errors or data_covariance is required.")

        if data_errors is not None:
            errors = self._as_vector(data_errors, "data_errors")
            if errors.shape != self.observed.shape:
                raise ValueError("data_errors must have the same shape as observed.")
            if np.any(errors <= 0.0):
                raise ValueError("All data_errors must be strictly positive.")
            self.data_covariance = np.diag(errors**2)
        else:
            self.data_covariance = self._validate_covariance(
                data_covariance, self._n_points, "data_covariance"
            )

        self.parameter_covariance = None
        self.jacobian = None
        self.prediction_covariance = None

        if parameter_covariance is not None:
            self.parameter_covariance = self._validate_covariance(
                parameter_covariance,
                self._n_model_parameters,
                "parameter_covariance",
            )
            self.jacobian = self._prepare_jacobian(jacobian, relative_step, absolute_step)
            self.prediction_covariance = (
                self.jacobian @ self.parameter_covariance @ self.jacobian.T
            )
            self.prediction_covariance = 0.5 * (
                self.prediction_covariance + self.prediction_covariance.T
            )
        elif jacobian is not None:
            raise ValueError("jacobian is useful only with parameter_covariance.")

    @staticmethod
    def _as_vector(values, name):
        values = np.asarray(values, dtype=float)
        if values.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional array.")
        if values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain finite values.")
        return values

    @staticmethod
    def _validate_covariance(covariance, size, name):
        covariance = np.asarray(covariance, dtype=float)
        if covariance.shape != (size, size):
            raise ValueError(f"{name} must have shape ({size}, {size}).")
        if not np.all(np.isfinite(covariance)):
            raise ValueError(f"{name} contains non-finite values.")
        if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
            raise ValueError(f"{name} must be symmetric.")
        covariance = 0.5 * (covariance + covariance.T)
        eigenvalues = np.linalg.eigvalsh(covariance)
        tolerance = 1e-12 * max(float(np.max(np.abs(eigenvalues))), 1.0)
        if np.min(eigenvalues) < -tolerance:
            raise ValueError(f"{name} must be positive semidefinite.")
        return covariance

    def _evaluate_model(self, parameters):
        values = np.asarray(self.model(self.x, *parameters), dtype=float)
        if values.shape != self.observed.shape:
            raise ValueError("model(x, *parameters) must match observed.shape.")
        if not np.all(np.isfinite(values)):
            raise ValueError("The model returned non-finite values.")
        return values

    def _prepare_jacobian(self, jacobian, relative_step, absolute_step):
        if jacobian is None:
            return self.numerical_jacobian(
                relative_step=relative_step, absolute_step=absolute_step
            )
        if callable(jacobian):
            matrix = np.asarray(jacobian(self.x, *self.parameters), dtype=float)
        else:
            matrix = np.asarray(jacobian, dtype=float)
        expected_shape = (self.n_points, self._n_model_parameters)
        if matrix.shape != expected_shape:
            raise ValueError(f"jacobian must have shape {expected_shape}.")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("jacobian contains non-finite values.")
        return matrix

    @property
    def n_points(self):
        return self._n_points

    @property
    def ndf(self):
        return self.observed.size - self.n_parameters

    @property
    def residuals(self):
        return self.observed - self.expected

    @property
    def data_errors(self):
        return self._diagonal_errors(self.data_covariance)

    @property
    def prediction_errors(self):
        if self.prediction_covariance is None:
            return None
        return self._diagonal_errors(self.prediction_covariance)

    @property
    def combined_covariance(self):
        if self.prediction_covariance is None:
            raise RuntimeError("parameter_covariance was not supplied.")
        return self.data_covariance + self.prediction_covariance

    @property
    def combined_errors(self):
        return self._diagonal_errors(self.combined_covariance)

    @staticmethod
    def _diagonal_errors(covariance):
        diagonal = np.diag(covariance)
        tolerance = 1e-12 * max(float(np.max(np.abs(diagonal))), 1.0)
        diagonal = np.where((diagonal < 0.0) & (diagonal >= -tolerance), 0.0, diagonal)
        if np.any(diagonal < 0.0):
            raise ValueError("Covariance matrix has negative diagonal entries.")
        return np.sqrt(diagonal)

    def numerical_jacobian(self, *, relative_step=None, absolute_step=0.0):
        """Central finite-difference Jacobian df(x_i)/dtheta_j."""
        if relative_step is None:
            relative_step = np.sqrt(np.finfo(float).eps)
        relative_step = float(relative_step)
        absolute_step = float(absolute_step)
        if relative_step <= 0.0 or absolute_step < 0.0:
            raise ValueError("relative_step must be > 0 and absolute_step must be >= 0.")

        jac = np.empty((self.observed.size, self.parameters.size), dtype=float)
        for j, value in enumerate(self.parameters):
            step = max(absolute_step, relative_step * max(abs(value), 1.0))
            plus = self.parameters.copy()
            minus = self.parameters.copy()
            plus[j] += step
            minus[j] -= step
            jac[:, j] = (self._evaluate_model(plus) - self._evaluate_model(minus)) / (2.0 * step)
        return jac

    @property
    def parameter_errors(self):
        if self.parameter_covariance is None:
            return None
        return self._diagonal_errors(self.parameter_covariance)

    @property
    def parameter_correlation(self):
        if self.parameter_covariance is None:
            return None
        errors = self.parameter_errors
        denominator = np.outer(errors, errors)
        correlation = np.zeros_like(self.parameter_covariance)
        np.divide(
            self.parameter_covariance, denominator, out=correlation, where=denominator > 0.0
        )
        positive = errors > 0.0
        correlation[np.diag_indices_from(correlation)] = positive.astype(float)
        return correlation

    def prediction_at(self, x, *, jacobian=None, relative_step=None, absolute_step=0.0):
        """Model value and propagated uncertainty at new x points."""
        if self.parameter_covariance is None:
            raise RuntimeError("parameter_covariance was not supplied.")
        x = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(x)):
            raise ValueError("x contains non-finite values.")
        expected = np.asarray(self.model(x, *self.parameters), dtype=float)
        if expected.ndim != 1 or expected.size == 0 or not np.all(np.isfinite(expected)):
            raise ValueError("model(x, *parameters) must return a finite 1D array.")

        if jacobian is None:
            if relative_step is None:
                relative_step = np.sqrt(np.finfo(float).eps)
            if relative_step <= 0.0 or absolute_step < 0.0:
                raise ValueError("relative_step must be > 0 and absolute_step must be >= 0.")
            matrix = np.empty((expected.size, self.parameters.size), dtype=float)
            for j, value in enumerate(self.parameters):
                step = max(float(absolute_step), float(relative_step) * max(abs(value), 1.0))
                plus = self.parameters.copy()
                minus = self.parameters.copy()
                plus[j] += step
                minus[j] -= step
                f_plus = np.asarray(self.model(x, *plus), dtype=float)
                f_minus = np.asarray(self.model(x, *minus), dtype=float)
                if f_plus.shape != expected.shape or f_minus.shape != expected.shape:
                    raise ValueError("The model output shape changed during differentiation.")
                matrix[:, j] = (f_plus - f_minus) / (2.0 * step)
        elif callable(jacobian):
            matrix = np.asarray(jacobian(x, *self.parameters), dtype=float)
        else:
            matrix = np.asarray(jacobian, dtype=float)

        required_shape = (expected.size, self.parameters.size)
        if matrix.shape != required_shape or not np.all(np.isfinite(matrix)):
            raise ValueError(f"jacobian must be finite and have shape {required_shape}.")

        covariance = matrix @ self.parameter_covariance @ matrix.T
        covariance = 0.5 * (covariance + covariance.T)
        return expected, covariance, self._diagonal_errors(covariance)

    def confidence_band(self, x=None, *, level=0.682689492, jacobian=None,
                        relative_step=None, absolute_step=0.0):
        """Gaussian confidence band for the fitted mean curve.

        Returns ``x, expected, lower, upper``.
        """
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie strictly between 0 and 1.")
        if x is None:
            x_values = self.x
            expected = self.expected
            if self.prediction_errors is None:
                raise RuntimeError("parameter_covariance was not supplied.")
            errors = self.prediction_errors
        else:
            x_values = np.asarray(x, dtype=float)
            expected, _, errors = self.prediction_at(
                x_values, jacobian=jacobian,
                relative_step=relative_step, absolute_step=absolute_step,
            )
        z = norm.ppf(0.5 * (1.0 + level))
        return x_values, expected, expected - z * errors, expected + z * errors

    def chi2_contributions(self, mode="fit", *, decorrelated=None):
        covariance = self.covariance(mode)
        off_diagonal = covariance - np.diag(np.diag(covariance))
        is_diagonal = np.allclose(off_diagonal, 0.0, atol=1e-14, rtol=1e-12)
        if decorrelated is None:
            decorrelated = not is_diagonal
        values = self.pulls(mode, decorrelated=decorrelated)
        return values**2

    def covariance(self, mode="fit"):
        if mode == "fit":
            return self.data_covariance
        if mode == "prediction":
            return self.combined_covariance
        raise ValueError("mode must be 'fit' or 'prediction'.")

    def chi2(self, mode="fit"):
        covariance = self.covariance(mode)
        residuals = self.residuals
        try:
            solved = np.linalg.solve(covariance, residuals)
        except np.linalg.LinAlgError as error:
            raise ValueError("The selected covariance matrix is singular.") from error
        return float(residuals @ solved)

    def reduced_chi2(self, mode="fit"):
        return self.chi2(mode) / self.ndf

    def p_value(self, mode="fit"):
        return float(chi2_distribution.sf(self.chi2(mode), self.ndf))

    def pulls(self, mode="fit", *, decorrelated=False):
        covariance = self.covariance(mode)
        if not decorrelated:
            return self.residuals / self._diagonal_errors(covariance)
        try:
            L = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            # Fallback: diagonal
            return self.residuals / self._diagonal_errors(covariance)
        return np.linalg.solve(L, self.residuals)

    def summary(self, mode="fit"):
        """Return a dict with chi2, reduced_chi2, p_value, ndf."""
        return {
            "chi2": self.chi2(mode),
            "reduced_chi2": self.reduced_chi2(mode),
            "p_value": self.p_value(mode),
            "ndf": self.ndf,
        }

    def report(self, mode="fit", parameter_names=None, precision=6):
        if parameter_names is None:
            parameter_names = [f"p{i}" for i in range(self.parameters.size)]
        if len(parameter_names) != self.parameters.size:
            raise ValueError("parameter_names must match the number of parameters.")
        if isinstance(precision, bool) or not isinstance(precision, (int, np.integer)) or precision < 1:
            raise ValueError("precision must be a positive integer.")

        result = self.summary(mode)
        lines = [
            "Fit statistics",
            "-" * 48,
            f"Mode                 : {mode}",
            f"Data points          : {self.n_points}",
            f"Free parameters      : {self.n_parameters}",
            f"Degrees of freedom   : {self.ndf}",
            f"Chi-square           : {result['chi2']:.{precision}g}",
            f"Reduced chi-square   : {result['reduced_chi2']:.{precision}g}",
            f"p-value              : {result['p_value']:.{precision}g}",
            "",
            "Parameters",
            "-" * 48,
        ]
        errors = self.parameter_errors
        for i, (name, value) in enumerate(zip(parameter_names, self.parameters)):
            if errors is None:
                lines.append(f"{name:<20} = {value:.{precision}g}")
            else:
                lines.append(f"{name:<20} = {value:.{precision}g} +/- {errors[i]:.{precision}g}")
        if self.parameter_correlation is not None:
            lines.extend([
                "",
                "Parameter correlation matrix",
                "-" * 48,
                np.array2string(self.parameter_correlation, precision=precision, suppress_small=False),
            ])
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers shared by the likelihood fits
# ---------------------------------------------------------------------------

def _bound_distance(params, bounds):
    """Distance from each parameter to its nearest bound."""
    distance = np.full(len(params), np.inf)
    if bounds is None:
        return distance
    if hasattr(bounds, "lb"):  # scipy.optimize.Bounds
        bounds = zip(
            np.broadcast_to(bounds.lb, len(params)),
            np.broadcast_to(bounds.ub, len(params)),
        )
    for i, (lo, hi) in enumerate(bounds):
        if lo is not None:
            distance[i] = min(distance[i], params[i] - lo)
        if hi is not None:
            distance[i] = min(distance[i], hi - params[i])
    return np.maximum(distance, 0.0)


def _hessian_steps(nll, params, f0, bounds):
    """Finite-difference steps matched to the curvature of the NLL.

    Each step is tuned until it raises the NLL by about 0.005, i.e. about
    0.1 standard deviations, whatever the scale of the parameter. Returns
    ``None`` if no usable step exists within the bounds.
    """
    target = 0.005
    noise = 1e5 * np.finfo(float).eps * max(abs(f0), 1.0)
    limits = _bound_distance(params, bounds)
    steps = np.empty(len(params))
    for i, value in enumerate(params):
        step = min(1e-4 * abs(value) or 1e-4, limits[i])
        for _ in range(60):
            if step <= 0.0 or not np.isfinite(step) or value + step == value:
                return None
            plus = params.copy(); plus[i] += step
            minus = params.copy(); minus[i] -= step
            rise = 0.5 * (
                nll(plus) + nll(minus)
            ) - f0
            if target / 4 <= rise <= target * 4:
                break
            if rise > noise:
                factor = float(np.clip(np.sqrt(target / rise), 0.1, 10.0))
            else:
                factor = 10.0
            if factor > 1.0 and step >= limits[i]:
                # The bound prevents a larger step: use it if measurable.
                if rise > noise:
                    break
                return None
            step = min(step * factor, limits[i])
        else:
            return None
        steps[i] = step
    return steps


def _likelihood_covariance(nll, params, bounds):
    """Inverse Hessian of the NLL, or ``None`` if it is not reliable."""
    f0 = nll(params)
    steps = _hessian_steps(nll, params, f0, bounds)
    if steps is None:
        return None

    def shifted(*shifts):
        point = params.copy()
        for index, sign in shifts:
            point[index] += sign * steps[index]
        return nll(point)

    # Hessian in units of the steps, so that parameters of very different
    # scales do not spoil the inversion.
    n = len(params)
    H = np.empty((n, n))
    for i in range(n):
        H[i, i] = shifted((i, 1)) - 2.0 * f0 + shifted((i, -1))
        for j in range(i + 1, n):
            H[i, j] = H[j, i] = 0.25 * (
                shifted((i, 1), (j, 1)) - shifted((i, 1), (j, -1))
                - shifted((i, -1), (j, 1)) + shifted((i, -1), (j, -1))
            )
    if not np.all(np.isfinite(H)):
        return None
    try:
        np.linalg.cholesky(H)  # fails unless positive definite
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        # With strongly correlated parameters (a polynomial far from x = 0)
        # the small errors of the differences can make an eigenvalue
        # negative. Measure again along the principal directions, with each
        # displacement raising the NLL by about as much as the steps did.
        cov = _hessian_along_directions(_shifted_along(nll, params, steps), H)
    if cov is None:
        return None
    # The inversion leaves rounding asymmetries, larger when the entries span
    # many orders of magnitude: a covariance must be exactly symmetric.
    cov = 0.5 * (cov + cov.T) * np.outer(steps, steps)
    if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) <= 0.0):
        return None
    return cov


def _shifted_along(nll, params, steps):
    """The NLL as a function of a displacement in units of the steps."""
    return lambda displacement: nll(params + displacement * steps)


def _hessian_along_directions(nll_at, H, passes=3):
    """Inverse Hessian, in units of the steps, from differences along the
    eigenvectors of a first estimate ``H``; ``None`` if still unreliable.

    Each pass measures the Hessian along the principal directions of the
    previous estimate, so that a poor first estimate improves.
    """
    n = len(H)
    f0 = nll_at(np.zeros(n))
    for _ in range(passes):
        eigenvalues, vectors = np.linalg.eigh(H)
        typical = np.max(np.abs(eigenvalues))
        scale = np.sqrt(typical / np.maximum(np.abs(eigenvalues), 1e-14 * typical))
        D = vectors * scale        # columns: displacements, in units of the steps
        G = np.empty((n, n))
        for i in range(n):
            G[i, i] = nll_at(D[:, i]) - 2.0 * f0 + nll_at(-D[:, i])
            for j in range(i + 1, n):
                G[i, j] = G[j, i] = 0.25 * (
                    nll_at(D[:, i] + D[:, j]) - nll_at(D[:, i] - D[:, j])
                    - nll_at(-D[:, i] + D[:, j]) + nll_at(-D[:, i] - D[:, j])
                )
        if not np.all(np.isfinite(G)):
            return None
        try:
            np.linalg.cholesky(G)
            return D @ np.linalg.inv(G) @ D.T
        except np.linalg.LinAlgError:
            inverse = np.linalg.inv(D)
            H = inverse.T @ G @ inverse
    return None


# ---------------------------------------------------------------------------
# Fit — binned fit
# ---------------------------------------------------------------------------

class Fit:
    """Unified nonlinear binned fit.

    Three methods are available:

    ``'curve_fit'``
        Chi-square fit with uncertainties on y.
    ``'poisson'``
        Maximum-likelihood fit of event counts. Use it for histograms with
        few events per bin, where a chi-square fit is biased, and keep the
        empty bins: they carry information.
    ``'odr'``
        Orthogonal distance regression, with uncertainties on x and y. Uses
        ``odrpack`` when it is installed, otherwise ``scipy.odr``.

    Parameters
    ----------
    model : callable
        Called as ``model(x, *params)``.
    x, y : array-like
        Data points. With ``method='poisson'``, ``y`` contains the unweighted
        counts and ``model`` returns the expected counts in each bin.
    yerr : array-like, optional
        Uncertainties on y. Required for meaningful chi-square. Not accepted
        with ``method='poisson'``, where they follow from the model.
    xerr : array-like, optional
        Uncertainties on x. Used only with ``method='odr'``; without them,
        x is taken as exact.
    p0 : sequence, optional
        Initial parameter guess. Required by ``'poisson'`` and ``'odr'``.
    bounds : pair of array-like, optional
        Lower and upper bounds on parameters (not used by ``'odr'``).
    method : {'curve_fit', 'poisson', 'odr'}
        Fitting method. ``'chi2'`` is accepted as a synonym of ``'curve_fit'``.
    fixed : sequence of int or str, optional
        Indices or names of parameters kept constant at their ``p0`` value.
    absolute_sigma : bool, default True
        Treat yerr as absolute standard deviations.
    parameter_names : list of str, optional
        Names used in the report.

    Notes
    -----
    For ``'poisson'``, ``chi2`` is Pearson's chi-square, with the variance of
    each bin equal to its expected count, and ``nll`` is half the likelihood
    ratio to the saturated model (Baker and Cousins, 1984). With very few
    expected events per bin the p-value is only approximate. For ``'odr'``,
    ``chi2`` and the pulls include the x uncertainties, propagated through
    the slope of the fitted model.
    """

    def __init__(
        self,
        model,
        x,
        y,
        *,
        yerr=None,
        xerr=None,
        p0=None,
        bounds=(-np.inf, np.inf),
        method="curve_fit",
        absolute_sigma=True,
        parameter_names=None,
        fixed=(),
    ):
        self.model = model
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.yerr = None if yerr is None else np.asarray(yerr, dtype=float)
        self.xerr = None if xerr is None else np.asarray(xerr, dtype=float)
        self.p0 = p0
        self.bounds = bounds
        self.method = "curve_fit" if method == "chi2" else method
        self.absolute_sigma = absolute_sigma
        self.parameter_names = parameter_names

        if self.x.shape != self.y.shape:
            raise ValueError("x and y must have the same shape.")
        if self.yerr is not None and self.yerr.shape != self.y.shape:
            raise ValueError("yerr shape mismatch.")
        if self.xerr is not None and self.xerr.shape != self.x.shape:
            raise ValueError("xerr shape mismatch.")

        if self.method == "poisson":
            if self.yerr is not None or self.xerr is not None:
                raise ValueError(
                    "method='poisson' does not use yerr or xerr: the "
                    "uncertainties follow from the expected counts."
                )
            if not np.all(np.isfinite(self.y)) or np.any(self.y < 0):
                raise ValueError("method='poisson' requires non-negative counts.")
        elif self.yerr is not None and not np.all(self.yerr > 0):
            raise ValueError(
                "yerr must be strictly positive. To fit counts with empty "
                "bins, use method='poisson'."
            )
        if self.method == "odr" and self.xerr is not None and not np.all(self.xerr > 0):
            raise ValueError("xerr must be strictly positive.")

        self._free = self._free_parameters(fixed)
        self.parameters = self.covariance = self.statistics = self.result = None
        self.nll = None

    # Raised when the likelihood cannot be computed at the starting values
    _invalid_start = "The model must return positive expected counts at p0."

    def _free_parameters(self, fixed):
        """Mask of the free parameters, or ``None`` when all of them are free."""
        if isinstance(fixed, (int, np.integer, str)):
            fixed = [fixed]
        fixed = list(fixed)
        if not fixed:
            return None
        if self.p0 is None:
            raise ValueError("Fixed parameters require p0.")
        p0 = np.atleast_1d(np.asarray(self.p0, dtype=float))
        free = np.ones(p0.size, dtype=bool)
        for parameter in fixed:
            if isinstance(parameter, str):
                if parameter not in (self.parameter_names or []):
                    raise ValueError(f"Unknown parameter name: {parameter!r}.")
                parameter = list(self.parameter_names).index(parameter)
            if not -p0.size <= parameter < p0.size:
                raise ValueError(f"Parameter index {parameter} is out of range.")
            free[parameter] = False
        if not np.any(free):
            raise ValueError("At least one parameter must be free.")
        # Equal bounds also keep them constant in likelihood scans of this fit.
        lower, upper = (
            np.broadcast_to(np.asarray(b, dtype=float), p0.shape) for b in self.bounds
        )
        self.bounds = (np.where(free, lower, p0), np.where(free, upper, p0))
        return free

    def _expand(self, values):
        """Full parameter vector from the values of the free parameters."""
        if self._free is None:
            return np.asarray(values, dtype=float)
        full = np.array(self.p0, dtype=float)
        full[self._free] = values
        return full

    def _select(self, values):
        """Entries of ``values`` that belong to the free parameters."""
        return values if self._free is None else values[self._free]

    def _store(self, values, covariance):
        """Store the result for the free parameters; fixed ones have no error."""
        self.parameters = self._expand(values)
        if covariance is not None:
            covariance = np.asarray(covariance, dtype=float)
            covariance = 0.5 * (covariance + covariance.T)
        self.covariance = covariance
        if self._free is not None and covariance is not None:
            full = np.zeros((self._free.size, self._free.size))
            full[np.ix_(self._free, self._free)] = covariance
            self.covariance = full

    def _predict(self, params):
        """Model prediction for each data point."""
        return np.asarray(self.model(self.x, *params), dtype=float)

    def _statistics_model(self):
        """Callable ``model(x, *parameters)`` used by the fit statistics."""
        return self.model

    def run(self, **kwargs):
        """Execute the fit and return ``self``."""
        if self.method in {"curve_fit", "least_squares"}:
            from scipy.optimize import curve_fit
            model, p0, bounds = self.model, self.p0, self.bounds
            if p0 is not None:
                def model(_, *values):
                    return self._predict(self._expand(values))

                p0 = self._select(np.atleast_1d(np.asarray(p0, dtype=float)))
            if self._free is not None:
                bounds = tuple(self._select(b) for b in bounds)
            self._store(*curve_fit(
                model,
                self.x,
                self.y,
                p0=p0,
                sigma=self.yerr,
                absolute_sigma=self.absolute_sigma,
                bounds=bounds,
                **kwargs,
            ))

        elif self.method == "poisson":
            self._run_poisson(**kwargs)

        elif self.method == "odr":
            self._run_odr()

        else:
            raise ValueError("method must be 'curve_fit', 'poisson' or 'odr'.")

        errors = self._data_errors()
        self.statistics = FitStatistics(
            self.x,
            self.y,
            self._statistics_model(),
            self.parameters,
            n_parameters=None if self._free is None else int(np.sum(self._free)),
            data_errors=errors,
            parameter_covariance=self.covariance,
        )
        return self

    def _run_odr(self):
        if self.p0 is None:
            raise ValueError("ODR requires p0.")
        p0 = self._select(np.atleast_1d(np.asarray(self.p0, dtype=float)))

        def odr_fcn(beta, x):
            return np.asarray(self.model(x, *self._expand(beta)), dtype=float)

        try:
            from odrpack import odr_fit
        except ImportError:
            odr_fit = None

        # Without xerr the x values are exact: both libraries would otherwise
        # assume an uncertainty of 1 on each of them.
        if odr_fit is not None:
            out = odr_fit(
                lambda x, beta: odr_fcn(beta, x),
                self.x,
                self.y,
                p0,
                weight_x=None if self.xerr is None else 1.0 / self.xerr**2,
                weight_y=None if self.yerr is None else 1.0 / self.yerr**2,
                task="OLS" if self.xerr is None else "explicit-ODR",
            )
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    from scipy.odr import ODR, Model, RealData
            except ImportError as error:
                raise ImportError(
                    "This version of SciPy has no scipy.odr: install odrpack "
                    "to use method='odr'."
                ) from error
            data = RealData(self.x, self.y, sx=self.xerr, sy=self.yerr)
            odr = ODR(data, Model(odr_fcn), beta0=p0)
            odr.set_job(fit_type=2 if self.xerr is None else 0)
            out = odr.run()

        if out.info not in (1, 2, 3):
            reason = getattr(out, "stopreason", "")
            if not isinstance(reason, str):
                reason = "; ".join(reason)
            warnings.warn(
                f"ODR fit may not have converged: {reason}",
                RuntimeWarning, stacklevel=3,
            )
        covariance = np.asarray(out.cov_beta, dtype=float)
        if not self.absolute_sigma:
            covariance = covariance * out.res_var
        self._store(out.beta, covariance)
        self.result = out

    def _run_poisson(self, **kwargs):
        from scipy.optimize import least_squares, minimize

        if self.p0 is None:
            raise ValueError("method='poisson' requires p0.")
        p0 = np.atleast_1d(np.asarray(self.p0, dtype=float))
        if not np.all(np.isfinite(self._deviance_residuals(p0))):
            raise ValueError(self._invalid_start)
        lower, upper = (
            self._select(np.broadcast_to(np.asarray(b, dtype=float), p0.shape))
            for b in self.bounds
        )
        p0 = self._select(p0)
        # Work in units of p0, so that parameters may have any scale.
        scale = np.where(p0 != 0.0, np.abs(p0), 1.0)
        pairs = list(zip(lower / scale, upper / scale))

        def nll(u):
            return self._neg_log_likelihood(self._expand(u * scale))

        # The sum of the squared deviance residuals is twice the NLL.
        start, converged, message = p0 / scale, False, ""
        try:
            result = least_squares(
                lambda u: self._deviance_residuals(self._expand(u * scale)),
                start,
                bounds=(lower / scale, upper / scale),
                **{"jac": "3-point", "x_scale": "jac", **kwargs},
            )
            start, converged, message = result.x, result.success, result.message
            covariance = _likelihood_covariance(nll, start, pairs)
        except (ValueError, np.linalg.LinAlgError):
            if np.any(p0 < lower) or np.any(p0 > upper):
                raise
            covariance = None  # the model became negative: use the simplex

        if covariance is None or not converged:
            simplex = minimize(nll, start, method="Nelder-Mead", bounds=pairs)
            if simplex.fun <= nll(start):
                result, start = simplex, simplex.x
                converged, message = simplex.success, simplex.message
            covariance = _likelihood_covariance(nll, start, pairs)

        self.result = result
        if covariance is not None:
            covariance = covariance * np.outer(scale, scale)
        self._store(start * scale, covariance)
        self.nll = self._neg_log_likelihood(self.parameters)
        if not converged:
            warnings.warn(
                f"Poisson fit did not converge: {message}",
                RuntimeWarning, stacklevel=3,
            )
        if covariance is None:
            warnings.warn(
                "Parameter errors are unavailable: the Hessian of the negative "
                "log-likelihood is not positive definite or a parameter is at "
                "its bound.",
                RuntimeWarning, stacklevel=3,
            )

    def _deviance_residuals(self, params):
        """Signed square roots of the Poisson deviance of each bin.

        NaN where the expected count is negative, or zero with events observed.
        """
        n = self.y
        mu = self._predict(params)
        if mu.shape != n.shape:
            raise ValueError("model(x, *parameters) must match y.shape.")
        with np.errstate(all="ignore"):
            log_term = np.where(n > 0, n * np.log(n / mu), 0.0)
            deviance = 2.0 * (mu - n + log_term)
            valid = np.isfinite(deviance) & ((mu > 0) | ((mu == 0) & (n == 0)))
            return np.where(
                valid, np.sign(n - mu) * np.sqrt(np.maximum(deviance, 0.0)), np.nan
            )

    def _data_errors(self):
        """Standard deviations used for the chi-square and the pulls."""
        if self.method == "poisson":
            expected = self._predict(self.parameters)
            return np.sqrt(np.maximum(expected, 1e-12))
        errors = self.yerr if self.yerr is not None else np.ones_like(self.y)
        if self.method == "odr" and self.xerr is not None:
            step = 1e-2 * self.xerr
            slope = (
                np.asarray(self.model(self.x + step, *self.parameters), dtype=float)
                - np.asarray(self.model(self.x - step, *self.parameters), dtype=float)
            ) / (2.0 * step)
            errors = np.hypot(errors, slope * self.xerr)
        return errors

    def _neg_log_likelihood(self, params):
        """-ln L up to a constant; half the chi-square for Gaussian errors."""
        if self.method == "poisson":
            residuals = self._deviance_residuals(params)
        else:
            self._check()
            expected = self._predict(params)
            residuals = (self.y - expected) / self.statistics.data_errors
        value = 0.5 * float(np.sum(residuals**2))
        return value if np.isfinite(value) else 1e300

    def _check(self):
        if self.statistics is None:
            raise RuntimeError("Call run() before accessing fit results.")

    @property
    def errors(self):
        self._check()
        return self.statistics.parameter_errors

    @property
    def correlation(self):
        self._check()
        return self.statistics.parameter_correlation

    @property
    def chi2(self):
        self._check()
        return self.statistics.chi2()

    @property
    def ndf(self):
        self._check()
        return self.statistics.ndf

    @property
    def reduced_chi2(self):
        self._check()
        return self.statistics.reduced_chi2()

    @property
    def p_value(self):
        self._check()
        return self.statistics.p_value()

    @property
    def residuals(self):
        self._check()
        return self.statistics.residuals

    @property
    def pulls(self):
        self._check()
        return self.statistics.pulls()

    def confidence_band(self, *args, **kwargs):
        self._check()
        return self.statistics.confidence_band(*args, **kwargs)

    def report(self):
        self._check()
        names = self.parameter_names
        if self._free is not None:
            names = names or [f"p{i}" for i in range(self._free.size)]
            names = [
                name if free else f"{name} (fixed)"
                for name, free in zip(names, self._free)
            ]
        report = self.statistics.report(parameter_names=names)
        header = self._report_header()
        return f"{header}\n\n{report}" if header else report

    def _report_header(self):
        if self.method == "poisson":
            return f"Poisson likelihood fit (min -ln L = {self.nll:.6g})"
        return ""


# ---------------------------------------------------------------------------
# UnbinnedFit — NEW in 0.3.0
# ---------------------------------------------------------------------------

class UnbinnedFit:
    """Unbinned extended or non-extended maximum-likelihood fit.

    The log-likelihood is maximized using ``scipy.optimize.minimize``
    (default method: ``'Nelder-Mead'``, with or without bounds).

    Parameter uncertainties are estimated from the inverse Hessian of
    ``-ln L`` (the covariance of the ML estimator). They are unavailable, and
    a warning is issued, when the Hessian cannot be computed reliably, for
    example because a parameter lies at one of its bounds. When ``extended=True``
    an extra Poisson term ``N_exp - N_obs ln N_exp`` is added to ``-ln L``.

    Parameters
    ----------
    pdf : callable
        Called as ``pdf(x, *params)`` and must return a non-negative array
        of the same shape as ``x``. **Need not be normalized.**
    data : array-like
        Unbinned observations.
    p0 : sequence
        Initial parameter values.
    bounds : list of (lo, hi) pairs, optional
        Parameter bounds. ``None`` entries are treated as ±∞.
    extended : bool, default False
        If True, include the Poisson yield penalty. The first parameter
        is then interpreted as the expected number of events (N_exp); the
        PDF normalization is used to compute the yield.
    xmin, xmax : float, optional
        Integration range for normalization. Required when ``extended=True``
        or when the PDF is not normalized to 1 on the data range.
    n_norm : int, default 1000
        Grid points for numerical normalization integral.
    parameter_names : list of str, optional
        Names used in the report.
    method : str, optional
        scipy.optimize.minimize method. Defaults to ``'Nelder-Mead'``.

    Attributes (after ``run()``)
    ----------------------------
    parameters : numpy.ndarray
    covariance : numpy.ndarray or None
    errors : numpy.ndarray or None
    nll : float
        Minimum negative log-likelihood.
    result : OptimizeResult
    """

    def __init__(
        self,
        pdf,
        data,
        p0,
        *,
        bounds=None,
        extended=False,
        xmin=None,
        xmax=None,
        n_norm=1000,
        parameter_names=None,
        method=None,
    ):
        if not callable(pdf):
            raise TypeError("pdf must be callable.")
        self.pdf = pdf
        self.data = np.asarray(data, dtype=float)
        if self.data.ndim != 1 or not np.all(np.isfinite(self.data)):
            raise ValueError("data must be a finite one-dimensional array.")
        self.p0 = np.asarray(p0, dtype=float)
        if self.p0.ndim != 1 or self.p0.size == 0:
            raise ValueError("p0 must be a non-empty one-dimensional array.")
        self.bounds = bounds
        self.extended = bool(extended)
        self.xmin = None if xmin is None else float(xmin)
        self.xmax = None if xmax is None else float(xmax)
        self.n_norm = int(n_norm)
        self.parameter_names = parameter_names
        self.method = method

        if self.extended and (self.xmin is None or self.xmax is None):
            raise ValueError("xmin and xmax are required for extended unbinned fits.")

        self.parameters = None
        self.covariance = None
        self.errors = None
        self.nll = None
        self.result = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _norm(self, params):
        """Numerical integral of pdf(x, *params) over [xmin, xmax]."""
        xs = np.linspace(self.xmin, self.xmax, self.n_norm)
        ys = np.asarray(self.pdf(xs, *params), dtype=float)
        return float(_trapezoid(ys, xs))

    def _neg_log_likelihood(self, params):
        pdf_values = np.asarray(self.pdf(self.data, *params), dtype=float)
        if np.any(pdf_values <= 0) or not np.all(np.isfinite(pdf_values)):
            return 1e300

        if self.xmin is not None and self.xmax is not None:
            norm = self._norm(params)
            if norm <= 0 or not np.isfinite(norm):
                return 1e300
            log_probs = np.log(pdf_values / norm)
        else:
            log_probs = np.log(pdf_values)

        nll = -float(np.sum(log_probs))

        if self.extended:
            # First parameter is the expected yield N_exp
            n_exp = float(params[0])
            if n_exp <= 0:
                return 1e300
            n_obs = len(self.data)
            nll += n_exp - n_obs * np.log(n_exp)

        return nll

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, **minimize_kwargs):
        """Execute the fit and return ``self``."""
        from scipy.optimize import minimize

        method = self.method
        if method is None:
            method = "Nelder-Mead"

        result = minimize(
            self._neg_log_likelihood,
            self.p0,
            method=method,
            bounds=self.bounds,
            **minimize_kwargs,
        )

        self.result = result
        self.parameters = np.asarray(result.x, dtype=float)
        self.nll = float(result.fun)

        if not result.success:
            warnings.warn(
                f"Unbinned fit did not converge: {result.message}",
                RuntimeWarning, stacklevel=2,
            )

        self.covariance = _likelihood_covariance(
            self._neg_log_likelihood, self.parameters, self.bounds
        )
        if self.covariance is None:
            self.errors = None
            warnings.warn(
                "Parameter errors are unavailable: the Hessian of the negative "
                "log-likelihood is not positive definite or a parameter is at "
                "its bound.",
                RuntimeWarning, stacklevel=2,
            )
        else:
            self.errors = np.sqrt(np.diag(self.covariance))

        return self

    def _check(self):
        if self.parameters is None:
            raise RuntimeError("Call run() before accessing fit results.")

    @property
    def correlation(self):
        self._check()
        if self.covariance is None:
            return None
        err = self.errors
        with np.errstate(invalid="ignore"):
            corr = self.covariance / np.outer(err, err)
        np.fill_diagonal(corr, 1.0)
        return corr

    def report(self, precision=6):
        """Human-readable fit report."""
        self._check()
        pnames = self.parameter_names or [f"p{i}" for i in range(self.parameters.size)]
        lines = [
            "Unbinned ML Fit",
            "-" * 48,
            f"Method               : {self.result.method if hasattr(self.result, 'method') else 'minimize'}",
            f"Data events          : {len(self.data)}",
            f"Free parameters      : {self.parameters.size}",
            f"Min -log L           : {self.nll:.{precision}g}",
            f"Converged            : {self.result.success}",
            "",
            "Parameters",
            "-" * 48,
        ]
        for i, (name, value) in enumerate(zip(pnames, self.parameters)):
            if self.errors is not None:
                lines.append(f"{name:<20} = {value:.{precision}g} +/- {self.errors[i]:.{precision}g}")
            else:
                lines.append(f"{name:<20} = {value:.{precision}g}  (errors unavailable)")
        if self.correlation is not None:
            lines.extend([
                "",
                "Parameter correlation matrix",
                "-" * 48,
                np.array2string(self.correlation, precision=precision, suppress_small=False),
            ])
        return "\n".join(lines)


__all__ = ["FitStatistics", "Fit", "UnbinnedFit"]
