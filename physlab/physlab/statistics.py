"""Statistical confidence intervals for counting experiments."""
from __future__ import annotations
import numpy as np
from scipy.stats import beta as beta_distribution
from scipy.stats import chi2, norm


def poisson_interval(n, confidence_level=0.682689492):
    """Garwood central confidence interval for Poisson means."""
    n = np.asarray(n)
    if np.any(n < 0) or np.any(np.floor(n) != n):
        raise ValueError("n must contain non-negative integers.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must lie between 0 and 1.")
    alpha = 1.0 - confidence_level
    lower = np.where(n == 0, 0.0, 0.5 * chi2.ppf(alpha / 2, 2 * n))
    upper = 0.5 * chi2.ppf(1 - alpha / 2, 2 * (n + 1))
    return lower, upper


def binomial_interval(passed, total, confidence_level=0.682689492, method="wilson"):
    """Binomial confidence interval: Wilson, Clopper-Pearson or Jeffreys."""
    k, n = np.broadcast_arrays(np.asarray(passed), np.asarray(total))
    if np.any(k < 0) or np.any(n < 0) or np.any(k > n):
        raise ValueError("Require 0 <= passed <= total.")
    if np.any(np.floor(k) != k) or np.any(np.floor(n) != n):
        raise ValueError("passed and total must contain integers.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must lie between 0 and 1.")
    alpha = 1.0 - confidence_level
    method = method.lower().replace("_", "-")
    lower = np.full(k.shape, np.nan, dtype=float)
    upper = np.full(k.shape, np.nan, dtype=float)
    valid = n > 0
    kv, nv = k[valid].astype(float), n[valid].astype(float)
    if method == "wilson":
        z = norm.ppf(1 - alpha / 2)
        phat = kv / nv
        den = 1 + z*z/nv
        center = (phat + z*z/(2*nv))/den
        half = z*np.sqrt(phat*(1-phat)/nv + z*z/(4*nv*nv))/den
        lower[valid], upper[valid] = center-half, center+half
    elif method in {"clopper-pearson", "exact"}:
        lower[valid] = np.where(kv == 0, 0, beta_distribution.ppf(alpha/2, kv, nv-kv+1))
        upper[valid] = np.where(kv == nv, 1, beta_distribution.ppf(1-alpha/2, kv+1, nv-kv))
    elif method == "jeffreys":
        lower[valid] = beta_distribution.ppf(alpha/2, kv+0.5, nv-kv+0.5)
        upper[valid] = beta_distribution.ppf(1-alpha/2, kv+0.5, nv-kv+0.5)
        lower[valid & (k == 0)] = 0.0
        upper[valid & (k == n)] = 1.0
    else:
        raise ValueError("method must be 'wilson', 'clopper-pearson', or 'jeffreys'.")
    # Protezione contro piccoli errori di arrotondamento numerico
    lower[valid] = np.clip(lower[valid], 0.0, 1.0)
    upper[valid] = np.clip(upper[valid], 0.0, 1.0)  

    return lower, upper

__all__ = ["poisson_interval", "binomial_interval"]
