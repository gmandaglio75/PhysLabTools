import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from physcanvas import (
    Arrow,
    Band,
    Box,
    HLine,
    Line,
    VLine,
)


def test_hline_draw_and_style():

    fig, ax = plt.subplots()

    artist = (
        HLine(2)
        .line_color("red")
        .line_style("--")
        .line_width(3)
        .draw(ax)
    )

    assert artist.get_color() == "red"
    assert artist.get_linewidth() == 3

    plt.close(fig)


def test_vline_draw_and_style():

    fig, ax = plt.subplots()

    artist = (
        VLine(2)
        .line_color("blue")
        .draw(ax)
    )

    assert artist.get_color() == "blue"

    plt.close(fig)


def test_line_partial_axis_ranges_are_validated():

    with pytest.raises(ValueError):
        HLine(
            1,
            xmin=-0.1,
        )

    with pytest.raises(ValueError):
        VLine(
            1,
            ymax=1.1,
        )


def test_vertical_band():

    fig, ax = plt.subplots()

    artist = (
        Band(1, 2)
        .fill_color("gray")
        .fill_alpha(0.2)
        .draw(ax)
    )

    assert artist is not None

    plt.close(fig)


def test_horizontal_band():

    fig, ax = plt.subplots()

    artist = (
        Band(
            1,
            2,
            orientation="horizontal",
        )
        .fill_color("orange")
        .draw(ax)
    )

    assert artist is not None

    plt.close(fig)


def test_band_validation():

    with pytest.raises(ValueError):
        Band(
            2,
            1,
        )

    with pytest.raises(ValueError):
        Band(
            1,
            2,
            orientation="diagonal",
        )


def test_box_draw():

    fig, ax = plt.subplots()

    box = (
        Box(
            1,
            2,
            3,
            4,
        )
        .line_color("black")
        .fill_color("orange")
        .fill_alpha(0.25)
    )

    patch = box.draw(ax)

    assert patch.get_width() == 2
    assert patch.get_height() == 2

    plt.close(fig)


def test_box_validation():

    with pytest.raises(ValueError):
        Box(
            2,
            0,
            1,
            1,
        )

    with pytest.raises(ValueError):
        Box(
            0,
            2,
            1,
            1,
        )


def test_arrow_draw():

    fig, ax = plt.subplots()

    arrow = (
        Arrow(
            0,
            0,
            1,
            2,
        )
        .line_color("purple")
        .line_width(2)
    )

    patch = arrow.draw(ax)

    assert patch in ax.patches

    plt.close(fig)


def test_arrow_mutation_scale_validation():

    with pytest.raises(ValueError):
        Arrow(
            0,
            0,
            1,
            1,
            mutation_scale=0,
        )


def test_canvas_can_draw_advanced_primitives():

    from physcanvas import Canvas

    with Canvas() as c:

        assert (
            c.draw(
                HLine(1)
            )
            is not None
        )

        assert (
            c.draw(
                VLine(2)
            )
            is not None
        )

        assert (
            c.draw(
                Band(0, 1)
                .fill_color("gray")
            )
            is not None
        )

        assert (
            c.draw(
                Box(
                    0,
                    0,
                    1,
                    1,
                )
            )
            is not None
        )

        assert (
            c.draw(
                Arrow(
                    0,
                    0,
                    1,
                    1,
                )
            )
            is not None
        )
