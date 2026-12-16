"""Active canvas, pads and styles limited to their canvas."""
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from physcanvas import Canvas, CanvasSplit, Function2D, Graph, HLine, active_canvas


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def test_last_canvas_is_active_until_closed():
    assert active_canvas() is None and not plt.get_fignums()
    a = Canvas("a")
    assert active_canvas() is a
    b = Canvas("b")
    assert active_canvas() is b
    assert a.cd() is a and active_canvas() is a
    a.close()
    assert active_canvas() is b
    b.close()
    assert active_canvas() is None


def test_a_matplotlib_figure_takes_over():
    c = Canvas()
    plt.figure()
    assert active_canvas() is None
    c.cd()
    assert active_canvas() is c and plt.gca() is c.axes


def test_canvas_on_existing_axes_is_active_only_on_request():
    _, ax = plt.subplots()
    c = Canvas(ax=ax)
    assert active_canvas() is None
    c.cd()
    assert active_canvas() is c


def test_with_block_restores_the_previous_canvas():
    a = Canvas()
    with Canvas() as b:
        assert active_canvas() is b
    assert active_canvas() is a


def test_split_pads():
    with CanvasSplit() as (top, bottom):
        assert active_canvas() is top
        bottom.cd()
        assert active_canvas() is bottom
        with pytest.raises(RuntimeError, match="own figure"):
            top.Divide(2)


def test_cd_reopens_a_canvas_closed_by_jupyter():
    a = Canvas("a")
    a.draw(Graph([0, 1], [0, 1]))
    plt.close("all")  # end of a cell
    assert active_canvas() is None
    b = Canvas("b")  # same figure number as a
    a.cd()
    assert active_canvas() is a
    assert len(plt.get_fignums()) == 2
    assert b.cd() is active_canvas()
    a.cd().close()
    assert active_canvas() is b


def test_divide_and_cd(tmp_path):
    c = Canvas("comparison")
    assert c.Divide(2, 2) is c
    assert len(c.figure.axes) == 4
    assert c.figure._suptitle.get_text() == "comparison"
    first = c.axes
    c.draw(Graph([0, 1], [0, 1]))
    c.cd(3).logy().x_title("third")
    third = c.axes
    assert third is not first and third.get_yscale() == "log"
    assert third.get_xlabel() == "third" and first.get_yscale() == "linear"
    # numbered along the rows
    assert third.get_subplotspec().rowspan.start == 1
    assert third.get_subplotspec().colspan.start == 0
    c.cd()  # keeps the pad
    assert c.axes is third
    c.tight_layout().save(tmp_path / "pads.png")


def test_invalid_pads():
    c = Canvas()
    with pytest.raises(ValueError, match="Divide"):
        c.cd(1)
    with pytest.raises(ValueError, match="positive"):
        c.Divide(0)
    c.Divide(2)
    c.Divide(3)  # still empty
    assert len(c.figure.axes) == 3
    for pad in (0, 4, -1):
        with pytest.raises(ValueError, match="from 1 to 3"):
            c.cd(pad)
    c.draw(Graph([0, 1], [0, 1]))
    with pytest.raises(RuntimeError, match="before drawing"):
        c.Divide(2)


def test_legend_uses_the_object_of_the_current_pad():
    from physcanvas import Legend
    c = Canvas().Divide(2)
    g = Graph([0, 1], [0, 1])
    c.draw(g)
    c.cd(2)
    with pytest.raises(ValueError, match="drawn"):
        c.legend(Legend().add(g, "g"))


def test_clear_keeps_titles_and_scales():
    c = Canvas("title").x_title("x").logy().x_range(0, 1)
    c.draw(Function2D(lambda x, y: x + y, 1, 100, 1, 100), option="Z")
    c.graph_errors([1, 2], [1, 2], yerr=1, label="points")
    c.draw(HLine(3))
    c.annotate("note")
    c.legend()
    c.twin_y("other").draw(Graph([0, 1], [0, 1]))
    assert len(c.figure.axes) == 3  # with the colorbar and the second axis
    c.clear()
    ax = c.axes
    assert c.figure.axes == [ax]
    assert not ax.has_data() and not ax.texts and not ax.containers
    assert ax.get_legend() is None
    assert (ax.get_title(), ax.get_xlabel(), ax.get_yscale()) == ("title", "x", "log")
    c.draw(Graph([10, 20], [1, 5]))
    assert 8 < ax.get_xlim()[0] < 10 and ax.get_ylim()[1] < 10


def test_drawing_replaces_only_when_something_was_drawn():
    c = Canvas().x_range(0, 7)
    with c.drawing(replace=True) as ax:
        ax.plot([1, 2], [1, 2])
        assert ax.get_xlim() == (0, 7)
    with c.drawing() as ax:
        ax.plot([1, 2], [1, 2])
    assert len(c.axes.lines) == 2
    with c.drawing(replace=True) as ax:
        assert not ax.lines


# --- styles ---------------------------------------------------------------------

def test_style_does_not_leak():
    before = mpl.rcParams.copy()
    a = Canvas(style="lecture")
    b = Canvas(style="atlas")
    a.draw(Graph([0, 1], [0, 1]))
    CanvasSplit(style="root")
    assert mpl.rcParams == before
    assert a.x_title("x").axes.xaxis.label.get_size() == 16
    assert b.x_title("x").axes.xaxis.label.get_size() == 14
    a.close()
    b.close()
    with Canvas(style="lecture"):
        assert mpl.rcParams["font.size"] == 14
    assert mpl.rcParams == before


def test_same_image_with_and_without_a_with_block():
    def pixels(c):
        c.draw(Graph([0, 1, 2], [0, 1, 4], label="data"))
        c.x_title("x").y_title("y").legend()
        c.figure.canvas.draw()
        return np.asarray(c.figure.canvas.buffer_rgba()).copy()

    for style in ("atlas", "minimal", "lecture"):
        free = pixels(Canvas("t", style=style))
        with Canvas("t", style=style) as c:
            np.testing.assert_array_equal(free, pixels(c))


def test_user_settings_apply_in_a_with_block():
    with Canvas() as c:
        mpl.rcParams["axes.labelsize"] = 30
        assert c.x_title("x").graph([0], [0]) is not None
        assert mpl.rcParams["axes.labelsize"] == 30


def test_new_figures_keep_the_settings_of_the_backend():
    """Jupyter turns on the interactive mode when its backend is loaded."""
    import subprocess
    import sys

    code = """
import matplotlib as mpl, matplotlib.pyplot as plt
original = plt.draw_if_interactive
def load():  # what loading the Jupyter backend does
    mpl.interactive(True)
    original()
plt.draw_if_interactive = load
from physcanvas import {name}
with {name}():
    pass
assert mpl.is_interactive()
"""
    for name in ("Canvas", "CanvasSplit"):
        subprocess.run(
            [sys.executable, "-c", code.format(name=name)], check=True,
        )


def test_show_in_a_later_cell(monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.extend(plt.get_fignums()))
    for c in (Canvas(), CanvasSplit()):
        plt.close("all")
        shown.clear()
        c.show()
        assert len(shown) == 1 and plt.gcf() is c.figure
        c.show()
        assert len(shown) == 2
