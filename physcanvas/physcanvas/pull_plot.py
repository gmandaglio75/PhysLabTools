"""Pull plot drawable for physcanvas — ToyStudy result visualisation.

``PullPlot`` draws a horizontal bar chart of parameter pulls
(fitted − true) / error for a set of parameters, with error bars and a
reference line at zero. This is the standard "nuisance parameter pull"
display used in HEP analysis notes.

It can be fed directly by a ``physanalysis.ToyStudy`` result or by plain arrays.

Typical usage::

    from physanalysis.toys import ToyStudy
    from physcanvas.pull_plot import PullPlot
    from physcanvas import Canvas

    study = ToyStudy(factory, generator, n_toys=500, true_values=[2.0, 0.5],
                     parameter_names=["mu", "sigma"]).run()

    with Canvas("Pull summary", height=400) as c:
        c.draw(PullPlot.from_toy_study(study))
        c.x_title("(fitted − true) / error")
        c.save("pulls.pdf")
"""
from __future__ import annotations

import numpy as np

from .drawable import Drawable


class PullPlot(Drawable):
    """Horizontal bar chart of parameter pulls.

    Parameters
    ----------
    names : list of str
        Parameter names (y-axis labels, bottom to top).
    pulls : array-like
        Pull values: (fitted − true) / error.
    errors : array-like, optional
        Uncertainty on the pull mean (e.g. std / sqrt(n_toys)).
    label : str, optional
    style : Style, optional
    """

    def __init__(
        self,
        names: list[str],
        pulls,
        *,
        errors=None,
        label: str | None = None,
        style=None,
    ):
        super().__init__(label=label, style=style)
        self.names = list(names)
        self.pulls = np.asarray(pulls, dtype=float)
        self.errors = None if errors is None else np.asarray(errors, dtype=float)

        if len(self.names) != len(self.pulls):
            raise ValueError("names and pulls must have the same length.")
        if self.errors is not None and len(self.errors) != len(self.pulls):
            raise ValueError("errors must have the same length as pulls.")

    # ------------------------------------------------------------------
    # Class-level constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_toy_study(cls, study, *, label=None, style=None) -> "PullPlot":
        """Build from a physanalysis ToyStudy that has been run.

        Parameters
        ----------
        study : ToyStudy (after .run())
        """
        if not study._ran:
            raise RuntimeError("Call study.run() before building a PullPlot.")

        good = study._good_results()
        if not good:
            raise RuntimeError("No converged toys in study.")

        n_p = len(good[0].parameters)
        names = study.parameter_names or [f"p{i}" for i in range(n_p)]

        pull_means = []
        pull_errs = []

        for i in range(n_p):
            try:
                pm = study.pull_mean(i)
                ps = study.pull_std(i)
                n_good = len([r for r in good if r.errors is not None])
                pull_means.append(pm)
                pull_errs.append(ps / np.sqrt(max(n_good, 1)))
            except RuntimeError:
                pull_means.append(np.nan)
                pull_errs.append(np.nan)

        return cls(
            names,
            pull_means,
            errors=pull_errs,
            label=label,
            style=style,
        )

    @classmethod
    def from_fit(cls, fit, *, true_values, label=None, style=None) -> "PullPlot":
        """Build from a single Fit result and known true values.

        Parameters
        ----------
        fit : Fit or UnbinnedFit (after .run())
        true_values : array-like
        """
        if fit.parameters is None:
            raise RuntimeError("Call fit.run() first.")

        params = np.asarray(fit.parameters, dtype=float)
        true = np.asarray(true_values, dtype=float)
        errors = getattr(fit, "errors", None)
        if errors is None:
            raise RuntimeError("fit has no errors — cannot compute pulls.")
        errors = np.asarray(errors, dtype=float)

        with np.errstate(invalid="ignore", divide="ignore"):
            pulls = np.where(errors > 0, (params - true) / errors, np.nan)

        names = getattr(fit, "parameter_names", None) or [f"p{i}" for i in range(len(params))]

        return cls(names, pulls, label=label, style=style)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw(self, ax, option=None, **kwargs):
        """Draw horizontal bars with optional error bars.

        Option string (case-insensitive)
        ---------------------------------
        ``"B"``  filled bars (default) instead of markers
        ``"P"``  markers (circles) instead of bars
        ``"S"``  draw ±1σ and ±2σ reference bands
        """
        text = "B" if option is None else str(option).upper()
        color = self.style.resolved_line_color() or "steelblue"
        n = len(self.names)
        y_pos = np.arange(n, dtype=float)

        # Reference bands
        if "S" in text:
            ax.axvspan(-2, 2, color="yellow", alpha=0.15, zorder=0)
            ax.axvspan(-1, 1, color="green", alpha=0.15, zorder=0)

        # Zero line
        ax.axvline(0.0, color="black", linewidth=0.8, zorder=1)

        if "P" in text:
            artist = ax.errorbar(
                self.pulls, y_pos,
                xerr=self.errors,
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=self.style.error_line_width,
                capsize=self.style.capsize,
                markersize=self.style.marker_size,
                linewidth=0,
                label=self.label,
                **kwargs,
            )
        else:
            # Horizontal bars
            bars = ax.barh(
                y_pos, self.pulls,
                color=color,
                alpha=0.7,
                height=0.5,
                label=self.label,
                **kwargs,
            )
            # Error bars on top
            if self.errors is not None:
                ax.errorbar(
                    self.pulls, y_pos,
                    xerr=self.errors,
                    fmt="none",
                    ecolor="black",
                    elinewidth=1.0,
                    capsize=3,
                )
            artist = bars

        # y-axis labels
        ax.set_yticks(y_pos)
        ax.set_yticklabels(self.names)
        ax.set_ylim(-0.7, n - 0.3)

        return artist


__all__ = ["PullPlot"]
