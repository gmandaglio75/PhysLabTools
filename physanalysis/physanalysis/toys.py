"""Toy Monte Carlo studies for physanalysis.

``ToyStudy`` runs a fit repeatedly on pseudodatasets generated from a
model, collects the results, and exposes pull histograms, bias estimates
and coverage checks — the standard frequentist validation workflow.

Typical usage::

    from physanalysis import Fit, GetRandom
    from physanalysis.toys import ToyStudy

    def model(x, mu, sigma):
        return np.exp(-0.5 * ((x - mu) / sigma)**2)

    true_params = [2.0, 0.5]
    gen = GetRandom(lambda x: model(x, *true_params), 0, 5, rng=0)

    def make_data():
        return gen.sample(500)

    template_fit = Fit(model, x=None, y=None, yerr=None, p0=true_params)

    study = ToyStudy(
        fit_factory=lambda data: Fit(
            model, x_bins, data, yerr=np.sqrt(data + 1),
            p0=true_params, parameter_names=["mu", "sigma"]
        ),
        data_generator=make_data,
        n_toys=500,
        rng=42,
    )
    study.run()
    print(study.report())

For unbinned fits use ``fit_factory`` returning an ``UnbinnedFit``.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .histogram import Histogram1D


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ToyResult:
    """Results from a single toy fit.

    Attributes
    ----------
    converged : bool
    parameters : numpy.ndarray or None
    errors : numpy.ndarray or None
    chi2 : float or None
    ndf : int or None
    p_value : float or None
    nll : float or None   (unbinned fits only)
    """
    converged: bool
    parameters: np.ndarray | None = None
    errors: np.ndarray | None = None
    chi2: float | None = None
    ndf: int | None = None
    p_value: float | None = None
    nll: float | None = None


# ---------------------------------------------------------------------------
# ToyStudy
# ---------------------------------------------------------------------------

class ToyStudy:
    """Repeated-fit toy MC study.

    Parameters
    ----------
    fit_factory : callable
        Called as ``fit_factory(data)`` where ``data`` is the output of
        ``data_generator()``.  Must return a ``Fit`` or ``UnbinnedFit``
        object *before* ``.run()`` is called.  The factory is called
        once per toy; it should build a fresh fit object each time.
    data_generator : callable
        Called with no arguments; returns one pseudodataset per toy.
        Can be a ``GetRandom`` instance (callable) or any zero-argument
        function returning an array.
    n_toys : int
        Number of pseudodatasets to generate and fit.
    true_values : array-like, optional
        True parameter values used to compute pulls and bias.
        If omitted, pulls are computed relative to the mean of fitted
        values (useful when no true value is known).
    parameter_names : list of str, optional
        Names used in the report and histogram labels.
    rng : int or numpy.random.Generator, optional
        Not used directly (the generators in ``fit_factory`` and
        ``data_generator`` control randomness), but stored for
        reproducibility bookkeeping.
    warn_on_failure : bool, default True
        Print a warning when a toy fit fails to converge.
    """

    def __init__(
        self,
        fit_factory: Callable,
        data_generator: Callable,
        n_toys: int,
        *,
        true_values=None,
        parameter_names=None,
        rng=None,
        warn_on_failure: bool = True,
    ):
        if not callable(fit_factory):
            raise TypeError("fit_factory must be callable.")
        if not callable(data_generator):
            raise TypeError("data_generator must be callable.")
        if isinstance(n_toys, bool) or not isinstance(n_toys, (int, np.integer)) or n_toys < 1:
            raise ValueError("n_toys must be a positive integer.")

        self.fit_factory = fit_factory
        self.data_generator = data_generator
        self.n_toys = int(n_toys)
        self.true_values = None if true_values is None else np.asarray(true_values, dtype=float)
        self.parameter_names = parameter_names
        self.rng = rng
        self.warn_on_failure = warn_on_failure

        self._results: list[ToyResult] = []
        self._ran = False

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    def run(self, *, verbose: bool = False) -> "ToyStudy":
        """Execute all toy fits and store results.

        Parameters
        ----------
        verbose : bool, default False
            Print progress every 10 % of toys.

        Returns
        -------
        self
        """
        self._results = []
        n_failed = 0
        milestone = max(1, self.n_toys // 10)

        for i in range(self.n_toys):
            if verbose and i % milestone == 0:
                print(f"  Toy {i}/{self.n_toys} …")

            data = self.data_generator()
            fit = self.fit_factory(data)

            try:
                fit.run()
                result = self._extract(fit)
            except Exception as exc:
                n_failed += 1
                result = ToyResult(converged=False)
                if self.warn_on_failure:
                    warnings.warn(
                        f"Toy {i} fit failed: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )

            self._results.append(result)

        self._ran = True
        if n_failed and self.warn_on_failure:
            warnings.warn(
                f"{n_failed}/{self.n_toys} toys failed to converge.",
                RuntimeWarning,
                stacklevel=2,
            )
        return self

    @staticmethod
    def _extract(fit) -> ToyResult:
        """Extract a ToyResult from a completed Fit or UnbinnedFit."""
        # Determine convergence
        converged = True
        params = getattr(fit, "parameters", None)
        if params is None:
            return ToyResult(converged=False)
        params = np.asarray(params, dtype=float)
        if not np.all(np.isfinite(params)):
            converged = False

        errors = getattr(fit, "errors", None)
        if errors is not None:
            errors = np.asarray(errors, dtype=float)

        # Binned fit
        chi2 = ndf = p_value = nll = None
        if hasattr(fit, "statistics") and fit.statistics is not None:
            try:
                chi2 = float(fit.chi2)
                ndf = int(fit.ndf)
                p_value = float(fit.p_value)
            except Exception:
                pass
        # Unbinned fit
        if hasattr(fit, "nll") and fit.nll is not None:
            nll = float(fit.nll)

        return ToyResult(
            converged=converged,
            parameters=params,
            errors=errors,
            chi2=chi2,
            ndf=ndf,
            p_value=p_value,
            nll=nll,
        )

    def _check(self):
        if not self._ran:
            raise RuntimeError("Call run() before accessing results.")

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def n_converged(self) -> int:
        self._check()
        return sum(1 for r in self._results if r.converged)

    @property
    def n_failed(self) -> int:
        self._check()
        return self.n_toys - self.n_converged

    @property
    def convergence_rate(self) -> float:
        self._check()
        return self.n_converged / self.n_toys

    def _good_results(self) -> list[ToyResult]:
        return [r for r in self._results if r.converged and r.parameters is not None]

    def _param_array(self) -> np.ndarray:
        """Shape (n_good, n_params)."""
        good = self._good_results()
        if not good:
            raise RuntimeError("No converged toys.")
        return np.vstack([r.parameters for r in good])

    def _error_array(self) -> np.ndarray | None:
        """Shape (n_good, n_params), or None if errors unavailable."""
        good = self._good_results()
        if not good:
            return None
        arrays = [r.errors for r in good]
        if any(a is None for a in arrays):
            return None
        return np.vstack(arrays)

    # ------------------------------------------------------------------
    # Statistics per parameter
    # ------------------------------------------------------------------

    def fitted_values(self, parameter: int = 0) -> np.ndarray:
        """Fitted values for one parameter across all converged toys."""
        self._check()
        return self._param_array()[:, parameter]

    def fitted_errors(self, parameter: int = 0) -> np.ndarray | None:
        """Fitted errors for one parameter, or None if unavailable."""
        self._check()
        errs = self._error_array()
        return None if errs is None else errs[:, parameter]

    def bias(self, parameter: int = 0) -> float:
        """Mean of (fitted − true) for one parameter.

        If ``true_values`` was not supplied, returns the mean deviation
        from the grand mean (always zero by definition in that case).
        """
        self._check()
        vals = self.fitted_values(parameter)
        if self.true_values is not None:
            return float(np.mean(vals - self.true_values[parameter]))
        return float(np.mean(vals - np.mean(vals)))

    def bias_significance(self, parameter: int = 0) -> float:
        """Bias / (std / sqrt(n_converged)) — how many sigma the bias is."""
        self._check()
        vals = self.fitted_values(parameter)
        n = len(vals)
        std = float(np.std(vals, ddof=1))
        b = self.bias(parameter)
        if std == 0 or n == 0:
            return np.nan
        return b / (std / np.sqrt(n))

    def pulls(self, parameter: int = 0) -> np.ndarray:
        """Pull = (fitted − true) / error for each converged toy.

        Requires ``true_values`` and fitted errors.
        Returns NaN entries where errors are zero or unavailable.
        """
        self._check()
        vals = self.fitted_values(parameter)
        errs = self.fitted_errors(parameter)
        if errs is None:
            raise RuntimeError(
                "Pull computation requires fitted errors (parameter_covariance)."
            )
        if self.true_values is None:
            raise RuntimeError(
                "Pull computation requires true_values."
            )
        true = self.true_values[parameter]
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.where(errs > 0, (vals - true) / errs, np.nan)
        return p

    def pull_mean(self, parameter: int = 0) -> float:
        p = self.pulls(parameter)
        return float(np.nanmean(p))

    def pull_std(self, parameter: int = 0) -> float:
        p = self.pulls(parameter)
        return float(np.nanstd(p, ddof=1))

    # ------------------------------------------------------------------
    # Histograms
    # ------------------------------------------------------------------

    def fitted_histogram(
        self,
        parameter: int = 0,
        bins: int = 50,
    ) -> Histogram1D:
        """Return a Histogram1D of fitted values for one parameter."""
        self._check()
        vals = self.fitted_values(parameter)
        return Histogram1D(vals, bins=bins)

    def pull_histogram(
        self,
        parameter: int = 0,
        bins: int = 50,
        pull_range: tuple[float, float] = (-5.0, 5.0),
    ) -> Histogram1D:
        """Return a Histogram1D of pulls for one parameter.

        Bins outside ``pull_range`` are counted as overflow/underflow.
        """
        self._check()
        p = self.pulls(parameter)
        finite_p = p[np.isfinite(p)]
        return Histogram1D(finite_p, bins=bins, range=pull_range)

    def chi2_histogram(self, bins: int = 50) -> Histogram1D:
        """Return a Histogram1D of chi-square values across toys."""
        self._check()
        chi2_vals = np.array([
            r.chi2 for r in self._good_results()
            if r.chi2 is not None
        ])
        if chi2_vals.size == 0:
            raise RuntimeError("No chi-square values available (unbinned fit?).")
        return Histogram1D(chi2_vals, bins=bins)

    def p_value_histogram(self, bins: int = 50) -> Histogram1D:
        """Return a Histogram1D of p-values across toys.

        Under the null hypothesis this should be uniform in [0, 1].
        """
        self._check()
        pvals = np.array([
            r.p_value for r in self._good_results()
            if r.p_value is not None
        ])
        if pvals.size == 0:
            raise RuntimeError("No p-values available.")
        return Histogram1D(pvals, bins=bins, range=(0.0, 1.0))

    # ------------------------------------------------------------------
    # Coverage
    # ------------------------------------------------------------------

    def coverage(
        self,
        confidence_level: float = 0.682689492,
        parameter: int = 0,
    ) -> float:
        """Fraction of toys where the CI contains the true value.

        A well-calibrated fit should return a coverage close to
        ``confidence_level``.

        Parameters
        ----------
        confidence_level : float
            Nominal coverage.
        parameter : int
            Parameter index.
        """
        self._check()
        if self.true_values is None:
            raise RuntimeError("Coverage requires true_values.")
        from scipy.stats import norm
        z = float(norm.ppf(0.5 * (1.0 + confidence_level)))

        good = self._good_results()
        errs = self._error_array()
        if errs is None:
            raise RuntimeError("Coverage requires fitted errors.")

        vals = self._param_array()[:, parameter]
        err_col = errs[:, parameter]
        true = self.true_values[parameter]

        in_interval = np.abs(vals - true) <= z * err_col
        return float(np.mean(in_interval))

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def report(self, precision: int = 4) -> str:
        """Human-readable summary of the toy study."""
        self._check()
        good = self._good_results()
        n_p = len(good[0].parameters) if good else 0
        names = self.parameter_names or [f"p{i}" for i in range(n_p)]

        lines = [
            "Toy MC Study",
            "=" * 52,
            f"Toys run            : {self.n_toys}",
            f"Converged           : {self.n_converged}  "
            f"({100 * self.convergence_rate:.1f} %)",
            f"Failed              : {self.n_failed}",
            "",
        ]

        if not good:
            lines.append("No converged toys — nothing to report.")
            return "\n".join(lines)

        params = self._param_array()
        errs = self._error_array()
        p = precision

        for i, name in enumerate(names):
            vals = params[:, i]
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=1))
            lines.append(f"Parameter: {name}")
            lines.append("-" * 40)

            if self.true_values is not None:
                true = self.true_values[i]
                b = self.bias(i)
                b_sig = self.bias_significance(i)
                lines.append(f"  True value        : {true:.{p}g}")
                lines.append(f"  Bias              : {b:.{p}g}  ({b_sig:.2f} σ)")

            lines.append(f"  Mean fitted       : {mean_val:.{p}g}")
            lines.append(f"  Std fitted        : {std_val:.{p}g}")

            if errs is not None:
                mean_err = float(np.mean(errs[:, i]))
                lines.append(f"  Mean fitted error : {mean_err:.{p}g}")
                if self.true_values is not None:
                    try:
                        pm = self.pull_mean(i)
                        ps = self.pull_std(i)
                        lines.append(f"  Pull mean         : {pm:.{p}g}")
                        lines.append(f"  Pull std          : {ps:.{p}g}  (ideal: 1.00)")
                    except RuntimeError:
                        pass

            lines.append("")

        return "\n".join(lines)

    def __repr__(self) -> str:
        status = "ran" if self._ran else "not run"
        return (
            f"ToyStudy(n_toys={self.n_toys}, "
            f"n_converged={self.n_converged if self._ran else '?'}, "
            f"status='{status}')"
        )


__all__ = ["ToyResult", "ToyStudy"]
