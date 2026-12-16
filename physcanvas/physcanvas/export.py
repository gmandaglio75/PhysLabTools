"""HTML interactive export for physcanvas.

``export_html``  — saves a Canvas or figure as a self-contained
                   interactive HTML page using mpld3 (if available)
                   or as a static embedded PNG (fallback).

``export_svg``   — saves a Canvas as a standalone SVG.

``export_multi`` — saves one figure in several formats at once.

Typical usage::

    from physcanvas import Canvas, HistPlot
    from physcanvas.export import export_html, export_multi

    with Canvas("My histogram") as c:
        c.draw(HistPlot(h).color("steelblue"))
        c.x_title("x")
        c.y_title("Events")
        export_html(c, "histogram.html")
        export_multi(c, "histogram", formats=["pdf", "png", "svg"])
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def export_html(
    canvas_or_fig,
    path: str | Path,
    *,
    title: str = "physcanvas figure",
    interactive: bool = True,
    dpi: int = 150,
) -> Path:
    """Save a Canvas or Matplotlib Figure as an HTML page.

    When ``mpld3`` is installed and ``interactive=True``, the figure is
    embedded as an interactive D3.js chart (hover tooltips, pan, zoom).
    Otherwise it falls back to a static base64-encoded PNG embedded in HTML.

    Parameters
    ----------
    canvas_or_fig : Canvas or matplotlib.figure.Figure
    path : str or path-like
        Output file. ``.html`` extension added if absent.
    title : str, default "physcanvas figure"
        ``<title>`` of the HTML page.
    interactive : bool, default True
        Attempt mpld3 interactive export.
    dpi : int, default 150
        Resolution for the PNG fallback.

    Returns
    -------
    Path
        The written file path.
    """
    import matplotlib.pyplot as plt
    fig = _extract_figure(canvas_or_fig)
    path = Path(path)
    if path.suffix.lower() != ".html":
        path = path.with_suffix(".html")

    if interactive:
        try:
            import mpld3
            html_body = mpld3.fig_to_html(fig)
            page = _wrap_html(html_body, title=title)
            path.write_text(page, encoding="utf-8")
            return path
        except ImportError:
            pass  # fall through to PNG fallback
        except Exception as error:  # e.g. mpld3 and Matplotlib do not match
            import warnings
            warnings.warn(
                f"mpld3 could not convert the figure ({error}); "
                "saving a static image instead.",
                RuntimeWarning, stacklevel=2,
            )

    # Fallback: base64-encoded PNG
    import io, base64
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")
    img_tag = f'<img src="data:image/png;base64,{b64}" style="max-width:100%;">'
    page = _wrap_html(img_tag, title=title)
    path.write_text(page, encoding="utf-8")
    return path


def export_svg(canvas_or_fig, path: str | Path, **kwargs) -> Path:
    """Save a Canvas or Figure as a standalone SVG file.

    Parameters
    ----------
    canvas_or_fig : Canvas or matplotlib.figure.Figure
    path : str or path-like
    **kwargs
        Forwarded to ``Figure.savefig``.

    Returns
    -------
    Path
    """
    fig = _extract_figure(canvas_or_fig)
    path = Path(path)
    if path.suffix.lower() != ".svg":
        path = path.with_suffix(".svg")
    fig.savefig(path, format="svg", bbox_inches="tight", **kwargs)
    return path


def export_multi(
    canvas_or_fig,
    stem: str | Path,
    *,
    formats: list[str] | None = None,
    dpi: int = 300,
    **kwargs,
) -> list[Path]:
    """Save one figure in multiple formats.

    Parameters
    ----------
    canvas_or_fig : Canvas or matplotlib.figure.Figure
    stem : str or path-like
        Base path without extension (e.g. ``"plots/my_figure"``).
    formats : list of str, default ["pdf", "png", "svg"]
        Output formats. Any format supported by Matplotlib is accepted;
        ``"html"`` triggers :func:`export_html`.
    dpi : int, default 300
    **kwargs
        Forwarded to ``Figure.savefig`` (not used for HTML).

    Returns
    -------
    list of Path
        Written file paths.
    """
    if formats is None:
        formats = ["pdf", "png", "svg"]

    fig = _extract_figure(canvas_or_fig)
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)

    written = []
    for fmt in formats:
        fmt = fmt.lower().lstrip(".")
        out = stem.with_suffix(f".{fmt}")
        if fmt == "html":
            export_html(fig, out)
        elif fmt == "svg":
            fig.savefig(out, format="svg", bbox_inches="tight", **kwargs)
        else:
            fig.savefig(out, format=fmt, dpi=dpi, bbox_inches="tight", **kwargs)
        written.append(out)

    return written


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_figure(obj):
    """Return a Matplotlib Figure from a Canvas or Figure."""
    import matplotlib.figure
    if isinstance(obj, matplotlib.figure.Figure):
        return obj
    if hasattr(obj, "figure"):
        return obj.figure
    raise TypeError(
        "Expected a physcanvas Canvas or a Matplotlib Figure, "
        f"got {type(obj).__name__}."
    )


def _wrap_html(body: str, *, title: str = "physcanvas") -> str:
    return (
        "<!DOCTYPE html>\n"
        "<html>\n"
        "<head>\n"
        f'  <meta charset="utf-8">\n'
        f'  <title>{title}</title>\n'
        "  <style>\n"
        "    body { font-family: sans-serif; margin: 20px; background: #fff; }\n"
        "    h1   { font-size: 1.1em; color: #333; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        f"<h1>{title}</h1>\n"
        f"{body}\n"
        "</body>\n"
        "</html>\n"
    )


__all__ = ["export_html", "export_svg", "export_multi"]
