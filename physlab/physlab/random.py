"""Fast inverse-CDF random sampling for arbitrary PDFs (1D and 2D)."""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_simpson


class GetRandom:
    """Generate random numbers distributed according to a user-defined 1D PDF.

    The PDF need not be normalized. A normalized CDF is built once on a
    regular grid using cumulative Simpson integration; subsequent sampling
    uses fast inverse interpolation.

    Parameters
    ----------
    pdf : callable
        Function accepting a NumPy array and returning non-negative values.
    xmin, xmax : float
        Finite sampling interval.
    n_grid : int, default 10001
        Number of CDF grid points (forced odd for Simpson accuracy).
    rng : None, int or numpy.random.Generator, optional
        Random generator or integer seed.
    """

    def __init__(self, pdf, xmin, xmax, n_grid=10001, rng=None):
        if not callable(pdf):
            raise TypeError("pdf must be callable.")
        xmin = float(xmin)
        xmax = float(xmax)
        if not np.isfinite(xmin) or not np.isfinite(xmax) or xmax <= xmin:
            raise ValueError("Require finite xmin < xmax.")
        if isinstance(n_grid, bool) or not isinstance(n_grid, (int, np.integer)) or n_grid < 3:
            raise ValueError("n_grid must be an integer >= 3.")
        if n_grid % 2 == 0:
            n_grid += 1

        self.pdf = pdf
        self.xmin = xmin
        self.xmax = xmax
        self.n_grid = int(n_grid)
        self.rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

        self.x = np.linspace(xmin, xmax, self.n_grid)
        self.y = np.asarray(pdf(self.x), dtype=float)
        if self.y.shape != self.x.shape:
            raise ValueError("pdf(x) must return an array with the same shape as x.")
        if not np.all(np.isfinite(self.y)) or np.any(self.y < 0):
            raise ValueError("pdf must return finite non-negative values on the interval.")
        if not np.any(self.y > 0):
            raise ValueError("pdf is zero throughout the requested interval.")

        cdf = cumulative_simpson(self.y, x=self.x, initial=0.0)
        norm = float(cdf[-1])
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("The PDF has a non-positive numerical integral.")
        cdf /= norm

        keep = np.r_[True, np.diff(cdf) > 0]
        self._cdf = cdf[keep]
        self._cdf_x = self.x[keep]
        if self._cdf[-1] < 1.0:
            self._cdf = np.r_[self._cdf, 1.0]
            self._cdf_x = np.r_[self._cdf_x, xmax]
        else:
            self._cdf[-1] = 1.0
            self._cdf_x[-1] = xmax
        self.normalization = norm

    def sample(self, size=1):
        """Return random variates as a NumPy array."""
        if isinstance(size, bool):
            raise ValueError("size must be an integer or tuple of integers.")
        if isinstance(size, (int, np.integer)):
            if size < 1:
                raise ValueError("size must be positive.")
        elif isinstance(size, tuple):
            if not size or any(
                isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1
                for v in size
            ):
                raise ValueError("size entries must be positive integers.")
        else:
            raise ValueError("size must be an integer or tuple of integers.")
        u = self.rng.random(size)
        return np.interp(u, self._cdf, self._cdf_x)

    def cdf(self, x):
        """Numerically evaluate the normalized CDF by interpolation."""
        x = np.asarray(x, dtype=float)
        return np.interp(x, self._cdf_x, self._cdf, left=0.0, right=1.0)

    def inverse_cdf(self, u):
        """Numerically invert the normalized CDF for u in [0, 1]."""
        u = np.asarray(u, dtype=float)
        if np.any(~np.isfinite(u)) or np.any((u < 0) | (u > 1)):
            raise ValueError("u must contain finite values in [0, 1].")
        return np.interp(u, self._cdf, self._cdf_x)

    def __call__(self, size=1):
        return self.sample(size)


class GetRandom2D:
    """Generate 2D random variates from an arbitrary non-negative 2D PDF.

    The PDF is sampled on a regular (nx, ny) grid. The marginal CDF of x is
    built first; for each x sample the conditional CDF of y|x is built by
    1D inverse-CDF lookup with bilinear interpolation between grid columns.

    Parameters
    ----------
    pdf : callable
        Called as ``pdf(x, y)`` where x and y are 2D meshgrid arrays of
        shape (nx, ny). Must return a non-negative array of the same shape.
    xmin, xmax : float
        Sampling range along x.
    ymin, ymax : float
        Sampling range along y.
    nx : int, default 501
        Grid points along x (forced odd).
    ny : int, default 501
        Grid points along y (forced odd).
    rng : None, int or numpy.random.Generator, optional
        Random generator or integer seed.
    """

    def __init__(
        self,
        pdf,
        xmin,
        xmax,
        ymin,
        ymax,
        *,
        nx=501,
        ny=501,
        rng=None,
    ):
        if not callable(pdf):
            raise TypeError("pdf must be callable.")
        xmin, xmax = float(xmin), float(xmax)
        ymin, ymax = float(ymin), float(ymax)
        for lo, hi, name in ((xmin, xmax, "x"), (ymin, ymax, "y")):
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                raise ValueError(f"Require finite {name}min < {name}max.")
        for n, name in ((nx, "nx"), (ny, "ny")):
            if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 3:
                raise ValueError(f"{name} must be an integer >= 3.")

        if nx % 2 == 0:
            nx += 1
        if ny % 2 == 0:
            ny += 1

        self.xmin, self.xmax = xmin, xmax
        self.ymin, self.ymax = ymin, ymax
        self.nx = int(nx)
        self.ny = int(ny)
        self.rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

        xs = np.linspace(xmin, xmax, self.nx)
        ys = np.linspace(ymin, ymax, self.ny)
        XX, YY = np.meshgrid(xs, ys, indexing="ij")  # shape (nx, ny)
        Z = np.asarray(pdf(XX, YY), dtype=float)
        if Z.shape != (self.nx, self.ny):
            raise ValueError("pdf(X, Y) must return an array of shape (nx, ny).")
        if not np.all(np.isfinite(Z)) or np.any(Z < 0):
            raise ValueError("pdf must return finite non-negative values on the grid.")
        if not np.any(Z > 0):
            raise ValueError("pdf is zero everywhere on the grid.")

        self._xs = xs
        self._ys = ys
        self._Z = Z

        # Marginal PDF of x: integrate over y using Simpson
        px = np.array([
            cumulative_simpson(Z[i, :], x=ys, initial=0.0)[-1]
            for i in range(self.nx)
        ])
        px_total = cumulative_simpson(px, x=xs, initial=0.0)
        norm = float(px_total[-1])
        if norm <= 0:
            raise ValueError("2D PDF has non-positive integral.")
        px_total /= norm

        keep = np.r_[True, np.diff(px_total) > 0]
        self._marginal_cdf = px_total[keep]
        self._marginal_x = xs[keep]
        if self._marginal_cdf[-1] < 1.0:
            self._marginal_cdf = np.r_[self._marginal_cdf, 1.0]
            self._marginal_x = np.r_[self._marginal_x, xmax]

        # Conditional CDFs of y|x for each x grid column
        self._conditional_cdfs = []  # list of (cdf_values, y_values)
        for i in range(self.nx):
            row = Z[i, :]
            if not np.any(row > 0):
                # Degenerate row: uniform fallback
                self._conditional_cdfs.append((np.array([0.0, 1.0]), np.array([ymin, ymax])))
                continue
            cdf = cumulative_simpson(row, x=ys, initial=0.0)
            cdf /= float(cdf[-1])
            keep_y = np.r_[True, np.diff(cdf) > 0]
            cdf_k = cdf[keep_y]
            y_k = ys[keep_y]
            if cdf_k[-1] < 1.0:
                cdf_k = np.r_[cdf_k, 1.0]
                y_k = np.r_[y_k, ymax]
            self._conditional_cdfs.append((cdf_k, y_k))

        self.normalization = norm

    def sample(self, size=1):
        """Return (x, y) variates as two NumPy arrays of shape (size,).

        Parameters
        ----------
        size : int
            Number of events to generate.

        Returns
        -------
        x, y : numpy.ndarray
            Correlated variates distributed according to the 2D PDF.
        """
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
            raise ValueError("size must be a positive integer.")
        size = int(size)

        # Sample x from marginal
        ux = self.rng.random(size)
        x_samples = np.interp(ux, self._marginal_cdf, self._marginal_x)

        # For each x sample, find the nearest grid column and sample y
        # Use bilinear interpolation between adjacent columns
        idx_float = np.interp(x_samples, self._xs, np.arange(self.nx))
        idx_lo = np.clip(idx_float.astype(int), 0, self.nx - 2)
        idx_hi = idx_lo + 1
        t = idx_float - idx_lo  # interpolation weight in [0, 1]

        uy = self.rng.random(size)
        y_samples = np.empty(size, dtype=float)
        for k in range(size):
            lo, hi, w = idx_lo[k], idx_hi[k], t[k]
            cdf_lo, y_lo = self._conditional_cdfs[lo]
            cdf_hi, y_hi = self._conditional_cdfs[hi]
            y_from_lo = float(np.interp(uy[k], cdf_lo, y_lo))
            y_from_hi = float(np.interp(uy[k], cdf_hi, y_hi))
            y_samples[k] = (1.0 - w) * y_from_lo + w * y_from_hi

        return x_samples, y_samples

    def __call__(self, size=1):
        return self.sample(size)


__all__ = ["GetRandom", "GetRandom2D"]
