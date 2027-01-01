"""physanalysis — Physics analysis toolkit built on NumPy and SciPy.

New in 0.14.0
-------------
- ``PeakFit``, ``PeakSearch.Fit`` — peaks with a tail (Crystal Ball) and resonances
  (Breit-Wigner, relativistic or not, and Voigt with the resolution) with ``shape``;
  starting and fixed values of the parameters with ``start`` and ``fixed``
- ``relativistic_breit_wigner``, ``expo_pol`` — function types for ``Fit``; the second,
  the exponential of a polynomial, is also a background for peaks

New in 0.13.0
-------------
- ``SidebandFit``             — background under a narrow signal from its sidebands, with its error
- ``sideband_scan``           — the same at many positions, for a search
- ``sideband_limits``         — CLs limits and p-values along the spectrum, with the
  systematic error of the fit

Fixed in 0.12.2
---------------
- Fits: the parameter covariance is made exactly symmetric; rounding in the
  inversion could make a fit stop with "parameter_covariance must be symmetric"

Fixed in 0.12.1
---------------
- ``Efficiency.Fit``: a clear message when the starting values leave [0, 1]

New in 0.12.0
-------------
- ``Efficiency.Fit``          — fit with the binomial likelihood, as ``TEfficiency::Fit``
- ``sigmoid``                 — turn-on curve with automatic starting values

Fixed in 0.11.1
---------------
- Parameter errors of Poisson and unbinned fits with strongly correlated
  parameters, such as a polynomial far from x = 0
- ``find_peaks``: one peak for each broad structure, no false peaks at the ends

New in 0.11.0
-------------
- ``Histogram1D.background``  — background under peaks (SNIP), as ``TSpectrum::Background``
- ``Histogram1D.find_peaks``  — peak search with a statistical threshold, as ``TSpectrum::Search``
- ``PeakFit``                 — fit of several Gaussian peaks plus a background

New in 0.10.0
-------------
- ``Graph1D`` asymmetric errors (``yerr_low``, ``yerr_high``...), as ``TGraphAsymmErrors``

New in 0.9.0
------------
- ``Graph1D.from_file``      — points read from a text file, as with ``TGraphErrors``
- ``Histogram1D.FillRandom``  — fill with random numbers from a function, as in ROOT

New in 0.8.1
------------
- ``GenPhaseSpace``          — full precision with massless and very fast particles

New in 0.8.0
------------
- ``cls_limit``, ``cls_test`` — CLs upper limits, as with ROOT's ``TLimit``

New in 0.7.0
------------
- ``Draw`` methods use the active canvas of ``physcanvas``, as in ROOT

New in 0.6.0
------------
- ``Graph1D``                — measured points with errors, with ROOT-named methods

New in 0.5.0
------------
- ``Function1D``, ``gaus``, ``expo``, ``pol1``... — functions similar to ``TF1``
- ``Histogram1D``            — ROOT-named methods such as ``Fit`` and ``Draw``

New in 0.4.0
------------
- ``ToyStudy``               — toy MC fit studies, pull histograms, coverage
- ``profile_likelihood_interval`` — asymmetric CI from profile likelihood scan
- ``profile_interval_from_fit``   — shortcut for Fit / UnbinnedFit objects
- ``delta_nll_scan``         — full profile likelihood scan for plotting
- ``likelihood_ratio_test``  — Wilks' theorem LRT
- ``feldman_cousins``        — Feldman-Cousins unified intervals (Poisson)
- ``SystematicBand``         — combined systematic uncertainty envelope
- ``MorphedTemplate``        — vertical template morphing (nuisance parameters)
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("physanalysis")
except PackageNotFoundError:
    __version__ = "0.14.0"

# --- Core (unchanged from 0.3.0) ---
from .random import GetRandom, GetRandom2D
from .histogram import HistogramOperations, Histogram1D
from .histogram2d import Histogram2D
from .fit import FitStatistics, Fit, UnbinnedFit
from .model import CompositeModel, ScaledModel
from .efficiency import Efficiency, EfficiencyFit
from .phase_space import GenPhaseSpace
from .statistics import poisson_interval, binomial_interval
from .vectors import (
    LorentzVector, four_vector, spatial, momentum, momentum2,
    minkowski_dot, mass, mass2, beta, gamma, boost, boost_to_rest,
    invariant_mass, invariant_mass2, pt, phi, theta, eta, rapidity,
    delta_phi, delta_r, transverse_mass,
)
from .events import Events
from .io import (
    save_histogram, load_histogram,
    save_histogram2d, load_histogram2d,
)

# --- New in 0.4.0 ---
from .toys import ToyResult, ToyStudy
from .interval import (
    delta_nll_scan,
    profile_likelihood_interval,
    profile_interval_from_fit,
    likelihood_ratio_test,
    feldman_cousins,
)
from .systematics import SystematicBand, SystematicVariation, MorphedTemplate

# --- New in 0.5.0 ---
from .function import (
    Function1D, FunctionType, gaus, expo, pol, pol0, pol1, pol2, pol3,
    expo_pol, breit_wigner, relativistic_breit_wigner, crystal_ball, sigmoid,
)
from .histogram_fit import HistogramFit

# --- New in 0.6.0 ---
from .graph import Graph1D, GraphFit

# --- New in 0.8.0 ---
from .cls import cls_limit, cls_test, CLsLimit, CLsResult

# --- New in 0.11.0 ---
from .peaks import PeakSearch, PeakFit, snip

# --- New in 0.13.0 ---
from .sidebands import SidebandFit, SidebandScan, sideband_scan
from .sideband_limits import GlobalPValue, SidebandLimits, sideband_limits

__all__ = [
    "__version__",
    # Random
    "GetRandom", "GetRandom2D",
    # Histograms
    "HistogramOperations", "Histogram1D", "Histogram2D",
    # Fit
    "FitStatistics", "Fit", "UnbinnedFit",
    # Models
    "CompositeModel", "ScaledModel",
    # Efficiency
    "Efficiency", "EfficiencyFit",
    # Phase space
    "GenPhaseSpace",
    # Statistics
    "poisson_interval", "binomial_interval",
    # Vectors
    "LorentzVector", "four_vector", "spatial", "momentum", "momentum2",
    "minkowski_dot", "mass", "mass2", "beta", "gamma", "boost",
    "boost_to_rest", "invariant_mass", "invariant_mass2", "pt", "phi",
    "theta", "eta", "rapidity", "delta_phi", "delta_r", "transverse_mass",
    # Events
    "Events",
    # IO
    "save_histogram", "load_histogram",
    "save_histogram2d", "load_histogram2d",
    # --- 0.4.0 ---
    "ToyResult", "ToyStudy",
    "delta_nll_scan", "profile_likelihood_interval",
    "profile_interval_from_fit", "likelihood_ratio_test", "feldman_cousins",
    "SystematicBand", "SystematicVariation", "MorphedTemplate",
    # --- 0.5.0 ---
    "Function1D", "FunctionType", "HistogramFit", "gaus", "expo", "pol",
    "pol0", "pol1", "pol2", "pol3", "expo_pol", "breit_wigner",
    "relativistic_breit_wigner", "crystal_ball", "sigmoid",
    # --- 0.6.0 ---
    "Graph1D", "GraphFit",
    # --- 0.8.0 ---
    "cls_limit", "cls_test", "CLsLimit", "CLsResult",
    # --- 0.11.0 ---
    "PeakSearch", "PeakFit", "snip",
    # --- 0.13.0 ---
    "SidebandFit", "SidebandScan", "sideband_scan",
    "GlobalPValue", "SidebandLimits", "sideband_limits",
]
