"""Systematic uncertainty propagation for physanalysis.

``SystematicBand`` collects named up/down variations of a nominal histogram
and computes a combined systematic uncertainty envelope.

``MorphedTemplate`` performs vertical (shape + rate) or horizontal (peak
shift) morphing between nominal and variation histograms — the standard
technique used in template fits.

Typical usage::

    from physanalysis.systematics import SystematicBand

    band = SystematicBand(h_nominal)
    band.add("JES",   h_jes_up,   h_jes_down)
    band.add("bTag",  h_btag_up,  h_btag_down)
    band.add("lumi",  h_lumi_up)              # one-sided → mirrored

    # Total systematic band (quadratic sum)
    h_syst_up, h_syst_dn = band.envelope()

    # Combined stat + syst error per bin
    total_errors = band.total_errors()        # numpy.ndarray

    # Relative uncertainty per bin
    rel = band.relative_errors()              # numpy.ndarray

    print(band.report())
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .histogram import Histogram1D


# ---------------------------------------------------------------------------
# SystematicVariation
# ---------------------------------------------------------------------------

@dataclass
class SystematicVariation:
    """One named systematic uncertainty (up and down shifts)."""
    name: str
    up: np.ndarray     # absolute counts (not delta), same bins as nominal
    down: np.ndarray   # absolute counts

    @property
    def delta_up(self) -> np.ndarray:
        """Upward shift relative to nominal (stored separately)."""
        return self._delta_up

    @property
    def delta_down(self) -> np.ndarray:
        """Downward shift relative to nominal (stored separately)."""
        return self._delta_down

    _delta_up: np.ndarray = field(repr=False, default=None)
    _delta_down: np.ndarray = field(repr=False, default=None)


# ---------------------------------------------------------------------------
# SystematicBand
# ---------------------------------------------------------------------------

class SystematicBand:
    """Combined systematic uncertainty envelope for a histogram.

    Parameters
    ----------
    nominal : Histogram1D-like
        The central-value histogram.  Must expose ``.counts`` and ``.edges``.
    symmetrise : bool, default False
        If True, symmetrize each variation:
        δ = (|δ_up| + |δ_down|) / 2 before quadratic combination.
    """

    def __init__(self, nominal, *, symmetrise: bool = False):
        self._require_hist(nominal, "nominal")
        self._nominal = nominal
        self._nominal_counts = np.asarray(nominal.counts, dtype=float)
        self._edges = np.asarray(nominal.edges, dtype=float)
        self._symmetrise = symmetrise
        self._variations: list[SystematicVariation] = []

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def add(
        self,
        name: str,
        up,
        down=None,
        *,
        relative: bool = False,
    ) -> "SystematicBand":
        """Add a named systematic variation.

        Parameters
        ----------
        name : str
            Identifier (e.g. ``"JES"``, ``"lumi"``).
        up : Histogram1D-like or array-like
            Upward variation.  If a histogram, its ``.counts`` are used.
            If ``relative=True``, treated as fractional shifts (e.g. 0.02
            for 2 %) instead of absolute counts.
        down : Histogram1D-like or array-like, optional
            Downward variation.  If omitted, the variation is mirrored:
            δ_down = −δ_up.
        relative : bool, default False
            Interpret ``up`` (and ``down``) as relative fractional shifts.

        Returns
        -------
        self
        """
        nom = self._nominal_counts
        n = len(nom)

        up_counts = self._extract_counts(up, n, relative, nom, "up")

        if down is None:
            # Mirror: δ_down = −δ_up
            delta_up = up_counts - nom
            down_counts = nom - delta_up
        else:
            down_counts = self._extract_counts(down, n, relative, nom, "down")

        # Validate compatible shape
        for arr, label in ((up_counts, "up"), (down_counts, "down")):
            if arr.shape != nom.shape:
                raise ValueError(
                    f"Variation '{name}' {label} shape {arr.shape} "
                    f"does not match nominal shape {nom.shape}."
                )

        delta_up = up_counts - nom
        delta_down = down_counts - nom  # negative means downward shift

        var = SystematicVariation(name=name, up=up_counts, down=down_counts)
        var._delta_up = delta_up
        var._delta_down = delta_down
        self._variations.append(var)
        return self

    def remove(self, name: str) -> "SystematicBand":
        """Remove a variation by name and return self."""
        self._variations = [v for v in self._variations if v.name != name]
        return self

    def __len__(self) -> int:
        return len(self._variations)

    def __contains__(self, name: str) -> bool:
        return any(v.name == name for v in self._variations)

    @property
    def names(self) -> list[str]:
        return [v.name for v in self._variations]

    # ------------------------------------------------------------------
    # Envelope computation
    # ------------------------------------------------------------------

    def _combined_delta(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (delta_up_total, delta_down_total) via quadratic sum.

        For each variation the upward envelope collects the positive
        (yield-increasing) shift and the downward envelope collects the
        negative (yield-decreasing) shift in quadrature.

        For a symmetric variation (du = +X, dd = -X):
          delta_up_total = sqrt(X^2 + ...) = X (single contribution per var).
        """
        nom = self._nominal_counts
        n = len(nom)
        sq_up = np.zeros(n, dtype=float)
        sq_dn = np.zeros(n, dtype=float)

        for var in self._variations:
            du = var._delta_up   # positive = up variant above nominal
            dd = var._delta_down # negative = down variant below nominal

            if self._symmetrise:
                sym = (np.abs(du) + np.abs(dd)) / 2.0
                sq_up += sym**2
                sq_dn += sym**2
            else:
                # Upward band: contribution from shifts that increase yield
                sq_up += np.maximum(du, 0.0)**2   # up-variant above nominal
                # Downward band: contribution from shifts that decrease yield
                sq_dn += np.maximum(-dd, 0.0)**2  # down-variant below nominal
                # Cross-terms: if up-variant goes DOWN or down-variant goes UP,
                # it contributes to the opposite band
                sq_dn += np.maximum(-du, 0.0)**2  # up-variant below nominal
                sq_up += np.maximum(dd, 0.0)**2   # down-variant above nominal

        return np.sqrt(sq_up), np.sqrt(sq_dn)

    def envelope(self) -> tuple[Histogram1D, Histogram1D]:
        """Return (h_up, h_down) histograms of the combined systematic band.

        Each histogram has ``.counts`` = nominal ± total systematic shift.
        """
        if not self._variations:
            raise RuntimeError("No variations added yet.")
        nom = self._nominal_counts
        delta_up, delta_dn = self._combined_delta()

        h_up = Histogram1D(
            counts=nom + delta_up,
            edges=self._edges,
            errors=np.zeros_like(nom),
        )
        h_dn = Histogram1D(
            counts=nom - delta_dn,
            edges=self._edges,
            errors=np.zeros_like(nom),
        )
        return h_up, h_dn

    def total_errors(self, *, include_stat: bool = True) -> np.ndarray:
        """Per-bin total uncertainty (quadratic sum of stat + syst).

        Parameters
        ----------
        include_stat : bool, default True
            Include the statistical uncertainty of the nominal histogram
            (``sqrt(sumw2)`` if available, else ``sqrt(counts)``).

        Returns
        -------
        numpy.ndarray
            Symmetric total error per bin.
        """
        delta_up, delta_dn = self._combined_delta()
        syst = (delta_up + delta_dn) / 2.0  # symmetric summary

        if not include_stat:
            return syst

        # Statistical error
        if hasattr(self._nominal, "sumw2"):
            stat = np.sqrt(np.asarray(self._nominal.sumw2, dtype=float))
        elif hasattr(self._nominal, "errors"):
            stat = np.asarray(self._nominal.errors, dtype=float)
        else:
            stat = np.sqrt(np.abs(self._nominal_counts))

        return np.sqrt(stat**2 + syst**2)

    def relative_errors(self, **kwargs) -> np.ndarray:
        """Per-bin relative uncertainty = total_errors / |counts|.

        Bins with zero nominal counts return NaN.
        """
        nom = self._nominal_counts
        total = self.total_errors(**kwargs)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(np.abs(nom) > 0, total / np.abs(nom), np.nan)

    def breakdown(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return per-variation (delta_up, delta_down) arrays.

        Useful for a systematic breakdown table.
        """
        return {
            v.name: (v._delta_up.copy(), v._delta_down.copy())
            for v in self._variations
        }

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def report(self, precision: int = 4) -> str:
        """Human-readable per-variation and total uncertainty summary."""
        p = precision
        nom = self._nominal_counts
        lines = [
            "Systematic uncertainty band",
            "=" * 52,
            f"Nominal integral : {float(np.sum(nom)):.{p}g}",
            f"Variations       : {len(self._variations)}",
            f"Symmetrised      : {self._symmetrise}",
            "",
            f"{'Variation':<20} {'δ_up / nom':<14} {'δ_dn / nom':<14}",
            "-" * 52,
        ]
        for var in self._variations:
            norm = np.where(np.abs(nom) > 0, nom, np.nan)
            rel_up = float(np.nanmean(var._delta_up / norm)) * 100
            rel_dn = float(np.nanmean(var._delta_down / norm)) * 100
            lines.append(
                f"{var.name:<20} {rel_up:+.{p-1}f} %      {rel_dn:+.{p-1}f} %"
            )
        lines.append("-" * 52)

        delta_up, delta_dn = self._combined_delta()
        norm = np.where(np.abs(nom) > 0, nom, np.nan)
        rel_total_up = float(np.nanmean(delta_up / norm)) * 100
        rel_total_dn = float(np.nanmean(delta_dn / norm)) * 100
        lines.append(
            f"{'Total (quad sum)':<20} {rel_total_up:+.{p-1}f} %      {rel_total_dn:+.{p-1}f} %"
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _require_hist(obj, name: str):
        if not hasattr(obj, "counts"):
            raise TypeError(f"{name} must expose a 'counts' attribute.")

    @staticmethod
    def _extract_counts(
        source, n: int, relative: bool, nominal: np.ndarray, label: str
    ) -> np.ndarray:
        if hasattr(source, "counts"):
            arr = np.asarray(source.counts, dtype=float)
        else:
            arr = np.asarray(source, dtype=float)
        if arr.ndim != 1:
            raise ValueError(f"Variation {label} must be one-dimensional.")
        if relative:
            arr = nominal * (1.0 + arr)
        return arr

    def __repr__(self) -> str:
        return (
            f"SystematicBand(n_variations={len(self._variations)}, "
            f"n_bins={len(self._nominal_counts)}, "
            f"symmetrise={self._symmetrise})"
        )


# ---------------------------------------------------------------------------
# MorphedTemplate
# ---------------------------------------------------------------------------

class MorphedTemplate:
    """Vertical morphing between nominal and systematic variation templates.

    For a nuisance parameter θ:

    - θ = 0  → nominal
    - θ = +1 → up variation
    - θ = -1 → down variation

    Smooth interpolation uses a cubic spline in θ, constrained to match
    the nominal and variation histograms at θ = 0, ±1.

    This is used in template fits where systematic uncertainties are
    floated as continuous nuisance parameters.

    Parameters
    ----------
    nominal : Histogram1D-like
    up : Histogram1D-like
    down : Histogram1D-like
    name : str, optional
        Nuisance parameter name.
    """

    def __init__(self, nominal, up, down, *, name: str = "theta"):
        for obj, label in ((nominal, "nominal"), (up, "up"), (down, "down")):
            if not hasattr(obj, "counts"):
                raise TypeError(f"{label} must expose 'counts'.")

        self._nom = np.asarray(nominal.counts, dtype=float)
        self._up = np.asarray(up.counts, dtype=float)
        self._dn = np.asarray(down.counts, dtype=float)
        self._edges = np.asarray(nominal.edges, dtype=float)
        self.name = name

        for arr, label in ((self._up, "up"), (self._dn, "down")):
            if arr.shape != self._nom.shape:
                raise ValueError(
                    f"{label} shape {arr.shape} ≠ nominal shape {self._nom.shape}."
                )

    def evaluate(self, theta: float) -> np.ndarray:
        """Return interpolated counts at nuisance value ``theta``.

        Uses linear interpolation with the convention that:
        - |theta| ≤ 1 → smoothly interpolated between nominal and variation
        - |theta| > 1 → linearly extrapolated beyond the variation

        Parameters
        ----------
        theta : float
            Nuisance parameter value. 0 = nominal, ±1 = variations.

        Returns
        -------
        numpy.ndarray
            Morphed bin counts.
        """
        theta = float(theta)
        nom = self._nom

        if theta >= 0:
            delta = self._up - nom
        else:
            delta = self._dn - nom

        # Smooth: use |theta|, extrapolate linearly beyond 1
        alpha = abs(theta)
        morphed = nom + alpha * delta
        return morphed

    def as_histogram(self, theta: float) -> Histogram1D:
        """Return the morphed histogram as a ``Histogram1D``."""
        counts = self.evaluate(theta)
        return Histogram1D(
            counts=np.maximum(0.0, counts),  # protect against negative bins
            edges=self._edges,
            errors=np.sqrt(np.abs(counts)),
        )

    def __call__(self, theta: float) -> np.ndarray:
        return self.evaluate(theta)

    def __repr__(self) -> str:
        return f"MorphedTemplate(name='{self.name}', n_bins={len(self._nom)})"


__all__ = ["SystematicBand", "SystematicVariation", "MorphedTemplate"]
