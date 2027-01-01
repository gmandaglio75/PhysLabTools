"""physcanvas — ROOT-inspired plotting on top of Matplotlib.

New in 0.9.0
------------
- :func:`fit_figure` draws a fit with its pulls, residuals or ratio below
- :meth:`Canvas.Divide` can share the axes of the pads and label them (a), (b)...

New in 0.8.0
------------
- :meth:`Canvas.update` redraws a plot while the data arrive, as
  ``c->Update()`` with ``gSystem->ProcessEvents()``
- :meth:`Canvas.animate` animations for the terminal, Jupyter and GIF files

New in 0.7.0
------------
- :func:`set_style` chooses the style of all the figures, as ``gROOT->SetStyle``
- ``"nab"`` style and color map, from the rootlogon.C of the Nab collaboration

Fixed in 0.6.1
--------------
- :class:`CanvasSplit` leaves out a label of the lower pad that would overlap
  one of the upper pad

New in 0.6.0
------------
- :class:`GraphErrors` accepts asymmetric errors, as ``TGraphAsymmErrors``

New in 0.5.0
------------
- :func:`set_interactive` shows each figure as soon as it is drawn, as in ROOT

New in 0.4.0
------------
- active canvas, as in ROOT: :func:`active_canvas`, :meth:`Canvas.cd`,
  :meth:`Canvas.Divide`, :meth:`Canvas.clear` and :meth:`Canvas.drawing`
- the style of a canvas no longer affects other figures

New in 0.3.0
------------
- :class:`SystematicBandPlot`  hatched syst. uncertainty band (physanalysis bridge)
- :class:`ScanPlot`            raw Δ(−ln L) profile likelihood scan drawable
- :class:`ParameterScan`       high-level scan with 1σ/2σ markers (physanalysis bridge)
- :class:`ScanAnimation`       GIF of successive profile likelihood scans
- :class:`HistWidget`          interactive Jupyter histogram explorer
- :class:`PullPlot`            horizontal pull-bar chart (ToyStudy bridge)
- :mod:`export`                HTML / SVG / multi-format export
  - :func:`export_html`
  - :func:`export_svg`
  - :func:`export_multi`
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("physcanvas")
except PackageNotFoundError:
    __version__ = "0.9.0"

# --- 0.1.0 / 0.2.0 ---
from .canvas import Canvas, active_canvas, set_interactive
from .split import CanvasSplit
from .confidence_band import ConfidenceBand
from .function import Function
from .function2d import Function2D
from .graph import Graph, GraphErrors
from .histogram import Hist2DPlot, HistPlot
from .stack import HistStack
from .efficiency import EffPlot
from .stats_box import StatsBox
from .legend import Legend
from .palette import Palette
from .primitives import Arrow, Band, Box, HLine, Line, Text, VLine
from .style import Style, available_styles, set_style, style_preset

# --- 0.3.0 ---
from .syst_band import SystematicBandPlot
from .scan import ScanPlot, ParameterScan, ScanAnimation
from .interactive import HistWidget
from .pull_plot import PullPlot
from .export import export_html, export_svg, export_multi

# --- 0.9.0 ---
from .figures import fit_figure


__all__ = [
    "__version__",

    # Canvas
    "Canvas",
    "CanvasSplit",
    "active_canvas",
    "set_interactive",

    # Drawables — curves and points
    "ConfidenceBand",
    "Function",
    "Function2D",
    "Graph",
    "GraphErrors",

    # Drawables — histograms
    "HistPlot",
    "Hist2DPlot",
    "HistStack",

    # Drawables — specialised
    "EffPlot",
    "StatsBox",

    # Primitives
    "Arrow",
    "Band",
    "Box",
    "HLine",
    "Line",
    "Text",
    "VLine",

    # Support
    "Legend",
    "Palette",
    "Style",
    "available_styles",
    "set_style",
    "style_preset",

    # --- 0.3.0 ---
    "SystematicBandPlot",
    "ScanPlot",
    "ParameterScan",
    "ScanAnimation",
    "HistWidget",
    "PullPlot",
    "export_html",
    "export_svg",
    "export_multi",

    # --- 0.9.0 ---
    "fit_figure",
]
