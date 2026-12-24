"""Profile likelihood scan plot and GIF animation for physcanvas.

``ScanPlot``       — single scan as a Drawable (Δ(−ln L) vs parameter)
``ParameterScan``  — drives physanalysis's delta_nll_scan and builds the plot
                     with confidence level markers at 1σ and 2σ
``ScanAnimation``  — saves a GIF showing successive scans (e.g. toy studies)

Typical usage::

    from physanalysis import UnbinnedFit
    from physanalysis.interval import delta_nll_scan
    from physcanvas.scan import ParameterScan

    fit = UnbinnedFit(pdf, data, p0=[2.0, 0.5], xmin=0, xmax=5).run()

    with Canvas("Profile likelihood") as c:
        scan = ParameterScan.from_fit(fit, parameter=0, n_points=80)
        c.draw(scan)
        c.x_title("μ")
        c.y_title("−2 Δ ln L")
        c.y_range(0, 10)
"""
from __future__ import annotations

import numpy as np

from .drawable import Drawable


# ---------------------------------------------------------------------------
# ScanPlot — raw scan drawable
# ---------------------------------------------------------------------------

class ScanPlot(Drawable):
    """Draw a Δ(−ln L) profile likelihood scan.

    Parameters
    ----------
    x : array-like
        Scanned parameter values.
    delta_nll : array-like
        Corresponding −2 Δ ln L values (= 2 * (NLL − NLL_min)).
    show_levels : bool, default True
        Draw horizontal reference lines at 1σ (1.0) and 2σ (4.0).
    label : str, optional
    style : Style, optional
    """

    # Δ(−ln L) thresholds for 1D intervals (χ²(1)/2)
    _LEVEL_1SIGMA = 1.0    # Δ(−ln L) = 0.5 → −2Δ = 1.0
    _LEVEL_2SIGMA = 4.0    # Δ(−ln L) = 2.0 → −2Δ = 4.0

    def __init__(
        self,
        x,
        delta_nll,
        *,
        show_levels: bool = True,
        label: str | None = None,
        style=None,
    ):
        super().__init__(label=label, style=style)
        self.x = np.asarray(x, dtype=float)
        self.delta_nll = np.asarray(delta_nll, dtype=float) * 2.0  # convert to -2ΔlnL
        if self.x.shape != self.delta_nll.shape:
            raise ValueError("x and delta_nll must have the same shape.")
        self.show_levels = show_levels

    def draw(self, ax, option=None, **kwargs):
        color = self.style.resolved_line_color() or "steelblue"

        artist = ax.plot(
            self.x,
            self.delta_nll,
            color=color,
            linestyle=self.style.line_style,
            linewidth=self.style.line_width,
            alpha=self.style.alpha,
            label=self.label,
            **kwargs,
        )[0]

        if self.show_levels:
            ax.axhline(
                self._LEVEL_1SIGMA,
                color="gray",
                linestyle="--",
                linewidth=1.0,
                alpha=0.7,
                label="1σ",
            )
            ax.axhline(
                self._LEVEL_2SIGMA,
                color="gray",
                linestyle=":",
                linewidth=1.0,
                alpha=0.7,
                label="2σ",
            )

        return artist


# ---------------------------------------------------------------------------
# ParameterScan — high-level builder
# ---------------------------------------------------------------------------

class ParameterScan(Drawable):
    """Profile likelihood scan with automatic interval markers.

    Build from a nll function directly, or use :meth:`from_fit` to
    extract everything from a physanalysis ``Fit`` or ``UnbinnedFit``.

    Parameters
    ----------
    x : array-like
        Scanned parameter values.
    delta_nll : array-like
        −2 Δ ln L values (convention used in physanalysis.interval).
        Values are internally multiplied by 2 for the standard display.
    best_val : float, optional
        Best-fit value of the parameter (draws a vertical marker).
    lower_1s, upper_1s : float, optional
        1σ interval edges (draws vertical markers).
    lower_2s, upper_2s : float, optional
        2σ interval edges.
    parameter_name : str, optional
        x-axis label suggestion (used by Canvas.x_title if set).
    label : str, optional
    style : Style, optional
    """

    def __init__(
        self,
        x,
        delta_nll,
        *,
        best_val: float | None = None,
        lower_1s: float | None = None,
        upper_1s: float | None = None,
        lower_2s: float | None = None,
        upper_2s: float | None = None,
        parameter_name: str | None = None,
        show_levels: bool = True,
        label: str | None = None,
        style=None,
    ):
        super().__init__(label=label, style=style)
        self.x = np.asarray(x, dtype=float)
        self._dnll = np.asarray(delta_nll, dtype=float)
        self.delta_nll_2 = self._dnll * 2.0  # −2 Δ ln L for display
        self.best_val = best_val
        self.lower_1s = lower_1s
        self.upper_1s = upper_1s
        self.lower_2s = lower_2s
        self.upper_2s = upper_2s
        self.parameter_name = parameter_name
        self.show_levels = show_levels

    # ------------------------------------------------------------------
    # Class-level constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_fit(
        cls,
        fit,
        parameter: int = 0,
        *,
        n_points: int = 80,
        n_sigma: float = 3.5,
        scan_range=None,
        compute_intervals: bool = True,
        parameter_name: str | None = None,
        label: str | None = None,
        style=None,
    ) -> "ParameterScan":
        """Build a scan from a physanalysis Fit or UnbinnedFit.

        Parameters
        ----------
        fit : Fit or UnbinnedFit (after .run())
        parameter : int
        n_points : int
        n_sigma : float
        scan_range : (lo, hi), optional
        compute_intervals : bool
            If True, compute 1σ and 2σ intervals via profile likelihood.
        parameter_name : str, optional
        """
        from physanalysis.interval import delta_nll_scan, profile_likelihood_interval

        if fit.parameters is None:
            raise RuntimeError("Call fit.run() before building a scan.")

        p0 = np.asarray(fit.parameters, dtype=float)

        # Build NLL function from fit
        if hasattr(fit, "_neg_log_likelihood"):
            nll_func = fit._neg_log_likelihood
        elif hasattr(fit, "statistics") and fit.statistics is not None:
            stats = fit.statistics

            def nll_func(params):
                try:
                    exp = np.asarray(stats.model(stats.x, *params), dtype=float)
                    res = stats.observed - exp
                    solved = np.linalg.solve(stats.data_covariance, res)
                    return 0.5 * float(res @ solved)
                except Exception:
                    return 1e300
        else:
            raise TypeError("Cannot extract NLL from this fit object.")

        bounds = _extract_bounds(fit)

        xs, dnll = delta_nll_scan(
            nll_func, p0, parameter,
            bounds=bounds,
            n_points=n_points,
            scan_range=scan_range,
            n_sigma=n_sigma,
        )

        best_val = float(p0[parameter])
        lower_1s = upper_1s = lower_2s = upper_2s = None

        if compute_intervals:
            try:
                lower_1s, upper_1s = profile_likelihood_interval(
                    nll_func, p0, parameter,
                    confidence_level=0.682689492,
                    bounds=bounds,
                    scan_range=scan_range,
                    n_points=n_points,
                    n_sigma=n_sigma,
                )
                lower_2s, upper_2s = profile_likelihood_interval(
                    nll_func, p0, parameter,
                    confidence_level=0.9545,
                    bounds=bounds,
                    scan_range=scan_range,
                    n_points=n_points,
                    n_sigma=n_sigma,
                )
            except RuntimeError:
                pass

        pname = parameter_name
        if pname is None and hasattr(fit, "parameter_names") and fit.parameter_names:
            names = fit.parameter_names
            if names and parameter < len(names):
                pname = names[parameter]

        return cls(
            xs, dnll,
            best_val=best_val,
            lower_1s=lower_1s, upper_1s=upper_1s,
            lower_2s=lower_2s, upper_2s=upper_2s,
            parameter_name=pname,
            label=label,
            style=style,
        )

    @classmethod
    def from_arrays(cls, x, delta_nll, **kwargs) -> "ParameterScan":
        """Build directly from arrays (Δ(−ln L) in physanalysis convention)."""
        return cls(x, delta_nll, **kwargs)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw(self, ax, option=None, **kwargs):
        """Draw the scan curve and interval markers."""
        color = self.style.resolved_line_color() or "steelblue"

        artist = ax.plot(
            self.x,
            self.delta_nll_2,
            color=color,
            linestyle=self.style.line_style,
            linewidth=self.style.line_width,
            alpha=self.style.alpha,
            label=self.label,
            **kwargs,
        )[0]

        # Reference lines
        if self.show_levels:
            ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.9, alpha=0.6)
            ax.axhline(4.0, color="gray", linestyle=":", linewidth=0.9, alpha=0.6)
            ax.text(self.x[-1], 1.05, "1σ", fontsize=8, color="gray", va="bottom", ha="right")
            ax.text(self.x[-1], 4.05, "2σ", fontsize=8, color="gray", va="bottom", ha="right")

        # Best-fit vertical marker
        if self.best_val is not None:
            ax.axvline(
                self.best_val,
                color=color,
                linestyle="--",
                linewidth=0.8,
                alpha=0.7,
            )

        # 1σ shading
        if self.lower_1s is not None and self.upper_1s is not None:
            mask = (self.x >= self.lower_1s) & (self.x <= self.upper_1s)
            ax.fill_between(
                self.x[mask],
                0,
                self.delta_nll_2[mask],
                alpha=0.15,
                color=color,
                label=f"1σ [{self.lower_1s:.4g}, {self.upper_1s:.4g}]",
            )

        # 2σ shading
        if self.lower_2s is not None and self.upper_2s is not None:
            mask2 = (self.x >= self.lower_2s) & (self.x <= self.upper_2s)
            ax.fill_between(
                self.x[mask2],
                0,
                self.delta_nll_2[mask2],
                alpha=0.07,
                color=color,
                label=f"2σ [{self.lower_2s:.4g}, {self.upper_2s:.4g}]",
            )

        return artist

    @property
    def interval_1sigma(self) -> tuple[float, float] | None:
        if self.lower_1s is not None and self.upper_1s is not None:
            return self.lower_1s, self.upper_1s
        return None

    @property
    def interval_2sigma(self) -> tuple[float, float] | None:
        if self.lower_2s is not None and self.upper_2s is not None:
            return self.lower_2s, self.upper_2s
        return None


# ---------------------------------------------------------------------------
# ScanAnimation — GIF of successive scans (e.g. toy pulls)
# ---------------------------------------------------------------------------

class ScanAnimation:
    """Save a GIF of a list of scan curves (e.g. from toy studies).

    Each frame shows all scans up to that point, building up the
    picture progressively — useful for visualising convergence of a
    toy MC study.

    Parameters
    ----------
    scans : list of (x, delta_nll) pairs
        Each element is a tuple of arrays as returned by
        ``physanalysis.interval.delta_nll_scan``.
    title : str, optional
    x_label, y_label : str, optional
    fps : int, default 5
    figsize : tuple, default (7, 5)
    style : str, optional
        physcanvas style preset. If omitted, the one chosen with :func:`set_style`.
    """

    def __init__(
        self,
        scans: list[tuple],
        *,
        title: str = "",
        x_label: str = "Parameter",
        y_label: str = "−2 Δ ln L",
        fps: int = 5,
        figsize: tuple[int, int] = (7, 5),
        style: str | None = None,
    ):
        self.scans = list(scans)
        self.title = title
        self.x_label = x_label
        self.y_label = y_label
        self.fps = fps
        self.figsize = figsize
        self.style = style

        if not self.scans:
            raise ValueError("scans must be non-empty.")

    def to_gif(self, path: str, *, max_frames: int | None = None) -> str:
        """Render and save the animation as a GIF.

        Parameters
        ----------
        path : str
            Output file path (should end in ``.gif``).
        max_frames : int, optional
            Maximum number of frames to render (subsamples if needed).

        Returns
        -------
        str
            The output path.
        """
        try:
            from PIL import Image as PILImage
        except ImportError as exc:
            raise ImportError(
                "GIF export requires Pillow: pip install Pillow"
            ) from exc

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import io

        from .canvas import load_backend
        from .style import _resolve

        scans = self.scans
        if max_frames is not None and len(scans) > max_frames:
            step = max(1, len(scans) // max_frames)
            scans = scans[::step]

        # Global y axis limit: cover all scans
        all_dnll2 = [d * 2.0 for _, d in self.scans]
        y_max = min(float(max(np.max(d) for d in all_dnll2)), 10.0) * 1.1

        frames = []
        load_backend()
        with plt.rc_context(_resolve(self.style)):
            for i, (x, dnll) in enumerate(scans):
                fig, ax = plt.subplots(figsize=self.figsize)
                # Draw all scans up to and including frame i
                for j, (xj, dj) in enumerate(scans[: i + 1]):
                    alpha = 0.3 if j < i else 1.0
                    lw = 0.6 if j < i else 1.8
                    ax.plot(xj, dj * 2.0, color="steelblue", alpha=alpha, linewidth=lw)

                ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
                ax.axhline(4.0, color="gray", linestyle=":", linewidth=0.8)
                ax.set_ylim(0, y_max)
                ax.set_xlabel(self.x_label)
                ax.set_ylabel(self.y_label)
                if self.title:
                    ax.set_title(f"{self.title}  (toy {i + 1}/{len(scans)})")
                fig.tight_layout()

                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=80)
                plt.close(fig)
                buf.seek(0)
                frames.append(PILImage.open(buf).copy())

        if not frames:
            raise RuntimeError("No frames generated.")

        duration_ms = max(1, int(1000 / self.fps))
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
        )
        return path

    def __repr__(self) -> str:
        return (
            f"ScanAnimation(n_scans={len(self.scans)}, "
            f"fps={self.fps}, title='{self.title}')"
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_bounds(fit):
    """Try to extract scipy-style bounds from a fit object."""
    bounds = getattr(fit, "bounds", None)
    if bounds is None:
        return None
    if isinstance(bounds, list):
        return bounds
    try:
        lo_arr, hi_arr = bounds
        p0 = np.asarray(fit.parameters, dtype=float)
        lo_arr = np.broadcast_to(np.asarray(lo_arr, dtype=float), p0.shape)
        hi_arr = np.broadcast_to(np.asarray(hi_arr, dtype=float), p0.shape)
        return list(zip(lo_arr.tolist(), hi_arr.tolist()))
    except Exception:
        return None


__all__ = ["ScanPlot", "ParameterScan", "ScanAnimation"]
