"""Graphical primitives for physcanvas."""

from __future__ import annotations

import math

from matplotlib.patches import FancyArrowPatch, Rectangle

from .drawable import Drawable


def _finite(value, name):
    """
    Convert a value to float and require it to be finite.
    """

    value = float(value)

    if not math.isfinite(value):
        raise ValueError(
            f"{name} must be finite."
        )

    return value


class Line(Drawable):
    """
    Line segment between two points in data coordinates.
    """

    def __init__(
        self,
        x1,
        y1,
        x2,
        y2,
        *,
        label=None,
        style=None,
    ):
        super().__init__(
            label=label,
            style=style,
        )

        self.x1 = _finite(x1, "x1")
        self.y1 = _finite(y1, "y1")
        self.x2 = _finite(x2, "x2")
        self.y2 = _finite(y2, "y2")

    def draw(
        self,
        ax,
        option=None,
        **kwargs,
    ):
        return ax.plot(
            [self.x1, self.x2],
            [self.y1, self.y2],
            color=self.style.resolved_line_color(),
            linestyle=self.style.line_style,
            linewidth=self.style.line_width,
            alpha=self.style.alpha,
            label=self.label,
            **kwargs,
        )[0]


class HLine(Drawable):
    """
    Horizontal line spanning the current axes width.

    Parameters
    ----------
    y : float
        Horizontal position in data coordinates.

    xmin, xmax : float, default=(0, 1)
        Fractional extent along the x direction.
    """

    def __init__(
        self,
        y,
        *,
        xmin=0.0,
        xmax=1.0,
        label=None,
        style=None,
    ):
        super().__init__(
            label=label,
            style=style,
        )

        self.y = _finite(y, "y")

        self.xmin = _finite(
            xmin,
            "xmin",
        )

        self.xmax = _finite(
            xmax,
            "xmax",
        )

        if not (
            0.0 <= self.xmin
            < self.xmax
            <= 1.0
        ):
            raise ValueError(
                "xmin and xmax must satisfy "
                "0 <= xmin < xmax <= 1."
            )

    def draw(
        self,
        ax,
        option=None,
        **kwargs,
    ):
        return ax.axhline(
            self.y,
            xmin=self.xmin,
            xmax=self.xmax,
            color=self.style.resolved_line_color(),
            linestyle=self.style.line_style,
            linewidth=self.style.line_width,
            alpha=self.style.alpha,
            label=self.label,
            **kwargs,
        )


class VLine(Drawable):
    """
    Vertical line spanning the current axes height.

    Parameters
    ----------
    x : float
        Vertical position in data coordinates.

    ymin, ymax : float, default=(0, 1)
        Fractional extent along the y direction.
    """

    def __init__(
        self,
        x,
        *,
        ymin=0.0,
        ymax=1.0,
        label=None,
        style=None,
    ):
        super().__init__(
            label=label,
            style=style,
        )

        self.x = _finite(x, "x")

        self.ymin = _finite(
            ymin,
            "ymin",
        )

        self.ymax = _finite(
            ymax,
            "ymax",
        )

        if not (
            0.0 <= self.ymin
            < self.ymax
            <= 1.0
        ):
            raise ValueError(
                "ymin and ymax must satisfy "
                "0 <= ymin < ymax <= 1."
            )

    def draw(
        self,
        ax,
        option=None,
        **kwargs,
    ):
        return ax.axvline(
            self.x,
            ymin=self.ymin,
            ymax=self.ymax,
            color=self.style.resolved_line_color(),
            linestyle=self.style.line_style,
            linewidth=self.style.line_width,
            alpha=self.style.alpha,
            label=self.label,
            **kwargs,
        )


class Band(Drawable):
    """
    Highlighted vertical or horizontal interval.

    Examples
    --------
    Vertical band::

        Band(1.8, 1.9)

    Horizontal band::

        Band(
            -1.0,
            1.0,
            orientation="horizontal",
        )
    """

    def __init__(
        self,
        lower,
        upper,
        *,
        orientation="vertical",
        label=None,
        style=None,
    ):
        super().__init__(
            label=label,
            style=style,
        )

        self.lower = _finite(
            lower,
            "lower",
        )

        self.upper = _finite(
            upper,
            "upper",
        )

        if self.upper <= self.lower:
            raise ValueError(
                "upper must be greater than lower."
            )

        orientation = str(
            orientation
        ).lower()

        if orientation not in (
            "vertical",
            "horizontal",
        ):
            raise ValueError(
                "orientation must be "
                "'vertical' or 'horizontal'."
            )

        self.orientation = orientation

    def draw(
        self,
        ax,
        option=None,
        **kwargs,
    ):
        properties = {
            "facecolor":
                self.style.resolved_fill_color(),
            "edgecolor":
                self.style.resolved_line_color(),
            "linewidth":
                self.style.line_width,
            "linestyle":
                self.style.line_style,
            "alpha":
                self.style.resolved_fill_alpha(),
            "label":
                self.label,
        }

        properties.update(kwargs)

        if self.orientation == "vertical":
            return ax.axvspan(
                self.lower,
                self.upper,
                **properties,
            )

        return ax.axhspan(
            self.lower,
            self.upper,
            **properties,
        )


class Box(Drawable):
    """
    Rectangle defined by two corners in data coordinates.

    Parameters
    ----------
    x1, y1 : float
        Lower-left corner.

    x2, y2 : float
        Upper-right corner.
    """

    def __init__(
        self,
        x1,
        y1,
        x2,
        y2,
        *,
        label=None,
        style=None,
    ):
        super().__init__(
            label=label,
            style=style,
        )

        self.x1 = _finite(x1, "x1")
        self.y1 = _finite(y1, "y1")

        self.x2 = _finite(x2, "x2")
        self.y2 = _finite(y2, "y2")

        if (
            self.x2 <= self.x1
            or self.y2 <= self.y1
        ):
            raise ValueError(
                "Box requires x2 > x1 "
                "and y2 > y1."
            )

    def draw(
        self,
        ax,
        option=None,
        **kwargs,
    ):
        patch = Rectangle(
            (
                self.x1,
                self.y1,
            ),
            self.x2 - self.x1,
            self.y2 - self.y1,
            facecolor=(
                self.style.resolved_fill_color()
            ),
            edgecolor=(
                self.style.resolved_line_color()
            ),
            linewidth=self.style.line_width,
            linestyle=self.style.line_style,
            alpha=(
                self.style.resolved_fill_alpha()
            ),
            label=self.label,
            **kwargs,
        )

        ax.add_patch(patch)

        return patch


class Arrow(Drawable):
    """
    Arrow between two points in data coordinates.

    Parameters
    ----------
    x1, y1 : float
        Starting point.

    x2, y2 : float
        Arrow tip.

    arrow_style : str, default="->"
        Matplotlib arrow style.

    mutation_scale : float, default=12
        Arrow-head scale.
    """

    def __init__(
        self,
        x1,
        y1,
        x2,
        y2,
        *,
        arrow_style="->",
        mutation_scale=12,
        label=None,
        style=None,
    ):
        super().__init__(
            label=label,
            style=style,
        )

        self.x1 = _finite(x1, "x1")
        self.y1 = _finite(y1, "y1")

        self.x2 = _finite(x2, "x2")
        self.y2 = _finite(y2, "y2")

        self.arrow_style = str(
            arrow_style
        )

        self.mutation_scale = _finite(
            mutation_scale,
            "mutation_scale",
        )

        if self.mutation_scale <= 0:
            raise ValueError(
                "mutation_scale must be positive."
            )

    def draw(
        self,
        ax,
        option=None,
        **kwargs,
    ):
        patch = FancyArrowPatch(
            (
                self.x1,
                self.y1,
            ),
            (
                self.x2,
                self.y2,
            ),
            arrowstyle=self.arrow_style,
            mutation_scale=self.mutation_scale,
            color=(
                self.style.resolved_line_color()
            ),
            linewidth=self.style.line_width,
            linestyle=self.style.line_style,
            alpha=self.style.alpha,
            label=self.label,
            **kwargs,
        )

        ax.add_patch(patch)

        return patch


class Text(Drawable):
    """
    Text annotation.

    Parameters
    ----------
    x, y : float
        Text position.

    text : str
        Text content.

    coordinates : {"data", "axes"}, default="data"
        Coordinate system.

        ``data`` uses the plot coordinates.

        ``axes`` uses normalized axes coordinates:
        (0, 0) is the lower-left and
        (1, 1) the upper-right.
    """

    def __init__(
        self,
        x,
        y,
        text,
        *,
        coordinates="data",
        label=None,
        style=None,
    ):
        super().__init__(
            label=label,
            style=style,
        )

        self.x = _finite(
            x,
            "x",
        )

        self.y = _finite(
            y,
            "y",
        )

        self.text = str(text)

        if coordinates not in (
            "data",
            "axes",
        ):
            raise ValueError(
                "coordinates must be "
                "'data' or 'axes'."
            )

        self.coordinates = coordinates

    def draw(
        self,
        ax,
        option=None,
        **kwargs,
    ):
        transform = (
            ax.transAxes
            if self.coordinates == "axes"
            else ax.transData
        )

        return ax.text(
            self.x,
            self.y,
            self.text,
            color=(
                self.style.color
                or self.style.resolved_line_color()
            ),
            alpha=self.style.alpha,
            transform=transform,
            **kwargs,
        )


__all__ = [
    "Line",
    "HLine",
    "VLine",
    "Band",
    "Box",
    "Arrow",
    "Text",
]
