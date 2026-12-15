"""Confidence intervals beyond the parabolic approximation.

Provides
--------
profile_likelihood_interval
    Scan the profile likelihood to find asymmetric confidence intervals
    for one parameter of interest, profiling over all others.

feldman_cousins
    Unified frequentist confidence intervals for Poisson counts with
    known background (Feldman & Cousins 1998, PRD 57, 3873).

likelihood_ratio_test
    Two-sided likelihood ratio test statistic −2 Δ ln L between two fits.

delta_nll_scan
    Return the full profile likelihood scan as arrays for plotting.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm, poisson


# ---------------------------------------------------------------------------
# Profile likelihood scan
# ---------------------------------------------------------------------------

def delta_nll_scan(
    nll_func,
    p0: np.ndarray,
    parameter: int = 0,
    *,
    bounds=None,
    n_points: int = 50,
    scan_range: tuple[float, float] | None = None,
    n_sigma: float = 3.0,
    method: str = "Nelder-Mead",
) -> tuple[np.ndarray, np.ndarray]:
    """Profile likelihood scan of one parameter.

    For each fixed value of ``parameter`` the negative log-likelihood is
    minimized over all other parameters.  Returns the scan values and
    the corresponding Δ(−ln L) = NLL(scan) − NLL(best).

    Parameters
    ----------
    nll_func : callable
        Called as ``nll_func(params)`` → float.
    p0 : array-like
        Best-fit parameter vector (the global minimum).
    parameter : int
        Index of the parameter of interest.
    bounds : list of (lo, hi), optional
        Bounds for all parameters used in the profile minimization.
    n_points : int, default 50
        Number of scan points.
    scan_range : (lo, hi), optional
        Range for the scanned parameter.  If omitted, an automatic range
        of ±``n_sigma`` estimated sigma around the best-fit is used.
    n_sigma : float, default 3.0
        Auto-range half-width in estimated sigma (used only when
        ``scan_range`` is None).
    method : str, default "Nelder-Mead"
        scipy.optimize.minimize method for the profile minimization.

    Returns
    -------
    scan_values : numpy.ndarray, shape (n_points,)
    delta_nll : numpy.ndarray, shape (n_points,)
        Δ(−ln L) = NLL(profile) − NLL(best).
    """
    p0 = np.asarray(p0, dtype=float)
    nll_best = float(nll_func(p0))

    if scan_range is None:
        # Estimate sigma from curvature at minimum
        step = max(abs(float(p0[parameter])) * 1e-4, 1e-6)
        p_plus = p0.copy(); p_plus[parameter] += step
        p_minus = p0.copy(); p_minus[parameter] -= step
        d2 = (nll_func(p_plus) - 2 * nll_best + nll_func(p_minus)) / step**2
        if d2 <= 0:
            sigma_est = abs(float(p0[parameter])) * 0.5 or 1.0
        else:
            sigma_est = 1.0 / np.sqrt(d2)
        lo = float(p0[parameter]) - n_sigma * sigma_est
        hi = float(p0[parameter]) + n_sigma * sigma_est
    else:
        lo, hi = float(scan_range[0]), float(scan_range[1])

    scan_vals = np.linspace(lo, hi, n_points)
    delta = np.empty(n_points, dtype=float)

    n_params = len(p0)

    for k, val in enumerate(scan_vals):
        if n_params == 1:
            # Only the parameter of interest
            p_fixed = np.array([val])
            delta[k] = max(0.0, float(nll_func(p_fixed)) - nll_best)
        else:
            # Minimize over nuisance parameters
            nuisance_p0 = np.delete(p0, parameter)
            nuisance_bounds = (
                None if bounds is None
                else [b for i, b in enumerate(bounds) if i != parameter]
            )

            def profile_nll(nuisance):
                params = np.insert(nuisance, parameter, val)
                return float(nll_func(params))

            res = minimize(
                profile_nll,
                nuisance_p0,
                method=method,
                bounds=nuisance_bounds,
                options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000},
            )
            profile_val = float(res.fun)
            delta[k] = max(0.0, profile_val - nll_best)

    return scan_vals, delta


def profile_likelihood_interval(
    nll_func,
    p0: np.ndarray,
    parameter: int = 0,
    *,
    confidence_level: float = 0.682689492,
    bounds=None,
    scan_range: tuple[float, float] | None = None,
    n_points: int = 100,
    n_sigma: float = 4.0,
    method: str = "Nelder-Mead",
) -> tuple[float, float]:
    """Asymmetric confidence interval via profile likelihood.

    Finds the values of ``parameter`` where
    Δ(−ln L) = 0.5 * χ²(cl, 1 dof).

    For a Gaussian likelihood this coincides with the parabolic
    (symmetric) interval; for non-Gaussian likelihoods it gives the
    correct asymmetric bounds.

    Parameters
    ----------
    nll_func : callable
        Negative log-likelihood, called as ``nll_func(params)`` → float.
    p0 : array-like
        Best-fit parameter vector.
    parameter : int
        Index of the parameter of interest.
    confidence_level : float, default 0.682689492 (1 sigma)
    bounds : list of (lo, hi), optional
    scan_range : (lo, hi), optional
    n_points : int, default 100
    n_sigma : float, default 4.0
        Auto-range half-width.
    method : str
        scipy.optimize.minimize method.

    Returns
    -------
    lower, upper : float
        Lower and upper confidence limits.

    Raises
    ------
    RuntimeError
        If the interval cannot be bracketed within the scan range.
    """
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1.")

    p0 = np.asarray(p0, dtype=float)
    # Target Δ(−ln L) = 0.5 * Δχ²
    target = 0.5 * float(chi2_dist.ppf(confidence_level, df=1))

    scan_vals, delta = delta_nll_scan(
        nll_func, p0, parameter,
        bounds=bounds,
        n_points=n_points,
        scan_range=scan_range,
        n_sigma=n_sigma,
        method=method,
    )

    best_val = float(p0[parameter])

    # Find lower bound: scan to the left of best_val
    left_mask = scan_vals <= best_val
    right_mask = scan_vals >= best_val

    def _find_root(xs, ys, side):
        """Find x where y = target by linear interpolation between grid points."""
        crossed = np.where(ys >= target)[0]
        if len(crossed) == 0:
            raise RuntimeError(
                f"Profile likelihood does not reach target Δ(−ln L)={target:.4f} "
                f"on the {side} side. Increase n_sigma or widen scan_range."
            )
        # First crossing from the best-fit outward
        idx = crossed[0]
        if idx == 0:
            return float(xs[0])
        # Linear interpolation
        x0, x1 = xs[idx - 1], xs[idx]
        y0, y1 = ys[idx - 1], ys[idx]
        if abs(y1 - y0) < 1e-15:
            return float(x0)
        return float(x0 + (target - y0) * (x1 - x0) / (y1 - y0))

    # Lower side: reverse order so we scan away from best toward lower values
    xs_lo = scan_vals[left_mask][::-1]
    ys_lo = delta[left_mask][::-1]
    xs_hi = scan_vals[right_mask]
    ys_hi = delta[right_mask]

    if len(xs_lo) < 2 or len(xs_hi) < 2:
        raise RuntimeError("Scan range is too narrow to find both interval edges.")

    lower = _find_root(xs_lo, ys_lo, "lower")
    upper = _find_root(xs_hi, ys_hi, "upper")

    return lower, upper


# ---------------------------------------------------------------------------
# Likelihood ratio test
# ---------------------------------------------------------------------------

def likelihood_ratio_test(
    nll_full: float,
    nll_reduced: float,
    n_extra_params: int,
) -> tuple[float, float]:
    """Wilks' theorem likelihood ratio test.

    Parameters
    ----------
    nll_full : float
        −ln L of the full (unconstrained) model.
    nll_reduced : float
        −ln L of the reduced (nested, constrained) model.
    n_extra_params : int
        Difference in number of free parameters.

    Returns
    -------
    test_statistic : float
        q = −2 (ln L_full − ln L_reduced) = 2 (NLL_reduced − NLL_full).
    p_value : float
        p-value under the χ²(n_extra_params) null distribution.
    """
    if n_extra_params <= 0:
        raise ValueError("n_extra_params must be a positive integer.")
    q = 2.0 * (float(nll_reduced) - float(nll_full))
    if q < 0:
        warnings.warn(
            f"Test statistic q = {q:.4g} < 0: the full model has HIGHER NLL "
            "than the reduced model. Check that the fits converged.",
            RuntimeWarning,
            stacklevel=2,
        )
        q = max(0.0, q)
    p = float(chi2_dist.sf(q, df=n_extra_params))
    return q, p


# ---------------------------------------------------------------------------
# Feldman-Cousins
# ---------------------------------------------------------------------------

def feldman_cousins(
    n_observed: int,
    mu_background: float,
    *,
    confidence_level: float = 0.9,
    mu_max: float | None = None,
    n_mu: int = 1000,
) -> tuple[float, float]:
    """Feldman-Cousins unified confidence interval for Poisson counts.

    Implements the original Feldman & Cousins (1998) ordering principle for
    a Poisson observable with known mean background ``mu_background``.

    The signal strength μ_s ≥ 0 is the parameter of interest.
    The total expected rate is μ_s + μ_b.

    Parameters
    ----------
    n_observed : int
        Observed count.
    mu_background : float
        Known mean background (μ_b ≥ 0).
    confidence_level : float, default 0.9
    mu_max : float, optional
        Upper bound on the signal scan range.  Defaults to
        ``n_observed + 10 * sqrt(n_observed + 1) + 10 * mu_background``.
    n_mu : int, default 1000
        Resolution of the signal strength scan.

    Returns
    -------
    lower, upper : float
        Feldman-Cousins lower and upper limits on μ_s.
        ``lower = 0`` when the interval is an upper limit only.

    Notes
    -----
    The algorithm scans a dense grid of μ_s values and for each one
    computes the acceptance region using the likelihood ratio ordering
    R(n | μ_s) = P(n | μ_s + μ_b) / P(n | μ̂_s + μ_b), where
    μ̂_s = max(0, n − μ_b) is the conditional MLE.

    For large n the result approaches the Gaussian interval; for
    small n (including n=0) it gives the correct upper limit.
    """
    if isinstance(n_observed, bool) or not isinstance(n_observed, (int, np.integer)) or n_observed < 0:
        raise ValueError("n_observed must be a non-negative integer.")
    if not np.isfinite(mu_background) or mu_background < 0:
        raise ValueError("mu_background must be a finite non-negative number.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1.")

    n_obs = int(n_observed)
    mu_b = float(mu_background)

    if mu_max is None:
        mu_max = float(n_obs + 10.0 * np.sqrt(n_obs + 1) + 10.0 * mu_b + 10.0)

    mu_s_grid = np.linspace(0.0, mu_max, n_mu)

    # Maximum observable count we need to consider
    n_max = max(n_obs + 1, int(mu_max + mu_b + 10.0 * np.sqrt(mu_max + mu_b + 1)) + 10)
    n_vals = np.arange(0, n_max + 1)

    lower = 0.0
    upper = mu_max

    lower_found = False
    upper_found = False

    # For each mu_s, build the acceptance region and check if n_obs is inside
    # We scan upward from 0 (lower bound = first mu_s where n_obs enters)
    # and find upper bound = last mu_s where n_obs is still inside.

    # Precompute P(n | mu_s + mu_b) for all n_vals and all mu_s values
    # This is expensive for large grids; we vectorize over n_vals.

    mu_total = mu_s_grid + mu_b  # shape (n_mu,)

    # For efficiency compute acceptance set membership for each mu_s
    in_set = np.zeros(n_mu, dtype=bool)

    # Precompute per-n conditional MLE denominator (independent of mu_s):
    # mu_hat_tot(n) = max(mu_b, n)  for each count value n
    log_p_best_per_n = np.array([
        float(poisson.logpmf(n, max(mu_b, float(n))))
        for n in n_vals
    ])

    for k, mu_s in enumerate(mu_s_grid):
        mu_tot = mu_s + mu_b

        # Likelihood ratio R(n; mu_s) = P(n|mu_s+mu_b) / P(n|mu_hat_tot(n))
        # using the per-n conditional MLE (Feldman & Cousins 1998 eq. 10)
        log_p_mu = poisson.logpmf(n_vals, mu_tot)
        with np.errstate(invalid="ignore"):
            lr = np.exp(log_p_mu - log_p_best_per_n)
        lr = np.where(np.isfinite(lr), lr, 0.0)

        # Order n values by likelihood ratio (descending)
        order = np.argsort(-lr)
        ordered_n = n_vals[order]
        ordered_p = np.exp(log_p_mu[order])

        # Build acceptance region: add n values in order until CL reached
        cumulative = 0.0
        acceptance = set()
        for n_k, p_k in zip(ordered_n, ordered_p):
            if cumulative >= confidence_level:
                break
            acceptance.add(int(n_k))
            cumulative += p_k

        in_set[k] = (n_obs in acceptance)

    # Lower bound: smallest mu_s where n_obs is in the acceptance set
    # Upper bound: largest mu_s where n_obs is in the acceptance set
    in_indices = np.where(in_set)[0]

    if len(in_indices) == 0:
        # Degenerate: return a point interval at the best-fit
        mu_hat_s = max(0.0, float(n_obs) - mu_b)
        return mu_hat_s, mu_hat_s

    lower = float(mu_s_grid[in_indices[0]])
    upper = float(mu_s_grid[in_indices[-1]])

    return lower, upper


# ---------------------------------------------------------------------------
# Convenience: profile interval from a Fit or UnbinnedFit object
# ---------------------------------------------------------------------------

def profile_interval_from_fit(
    fit,
    parameter: int = 0,
    *,
    confidence_level: float = 0.682689492,
    **kwargs,
) -> tuple[float, float]:
    """Profile likelihood interval extracted from a physlab fit object.

    Works with both ``Fit`` (binned) and ``UnbinnedFit``.

    Parameters
    ----------
    fit : Fit or UnbinnedFit (after .run())
    parameter : int
    confidence_level : float
    **kwargs
        Forwarded to :func:`profile_likelihood_interval`.
    """
    if fit.parameters is None:
        raise RuntimeError("Call fit.run() before computing profile intervals.")

    p0 = np.asarray(fit.parameters, dtype=float)

    # Build the NLL function from the fit object
    if hasattr(fit, "_neg_log_likelihood"):
        # UnbinnedFit exposes this directly
        nll_func = fit._neg_log_likelihood
    elif hasattr(fit, "statistics") and fit.statistics is not None:
        # Binned Fit: reconstruct chi2 / 2 as NLL proxy
        stats = fit.statistics

        def nll_func(params):
            try:
                expected = np.asarray(stats.model(stats.x, *params), dtype=float)
                residuals = stats.observed - expected
                solved = np.linalg.solve(stats.data_covariance, residuals)
                return 0.5 * float(residuals @ solved)
            except Exception:
                return 1e300
    else:
        raise TypeError(
            "Cannot extract NLL function from this fit object. "
            "Use profile_likelihood_interval directly."
        )

    bounds = getattr(fit, "bounds", None)
    if bounds is not None and not isinstance(bounds, list):
        # curve_fit style: (-inf, inf) or pair of arrays → convert
        try:
            lo_arr, hi_arr = bounds
            lo_arr = np.broadcast_to(np.asarray(lo_arr, dtype=float), p0.shape)
            hi_arr = np.broadcast_to(np.asarray(hi_arr, dtype=float), p0.shape)
            bounds = list(zip(lo_arr.tolist(), hi_arr.tolist()))
        except Exception:
            bounds = None

    return profile_likelihood_interval(
        nll_func, p0, parameter,
        confidence_level=confidence_level,
        bounds=bounds,
        **kwargs,
    )


__all__ = [
    "delta_nll_scan",
    "profile_likelihood_interval",
    "profile_interval_from_fit",
    "likelihood_ratio_test",
    "feldman_cousins",
]
