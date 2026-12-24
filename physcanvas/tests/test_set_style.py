"""Style of the session, as gROOT->SetStyle."""
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from physcanvas import Canvas, CanvasSplit, Function2D, available_styles, set_style


@pytest.fixture(autouse=True)
def clean():
    before = dict(mpl.rcParams)
    yield
    plt.close("all")
    set_style()
    assert dict(mpl.rcParams) == before


def label_size(canvas):
    return canvas.axes.xaxis.label.get_size()


@pytest.mark.parametrize("name", available_styles())
def test_every_style_applies_and_is_undone(name):
    set_style(name)
    c = Canvas()
    c.x_title("x")
    c.figure.canvas.draw()


def test_applies_to_canvases_and_matplotlib():
    set_style("nab")
    assert label_size(Canvas()) == 22
    assert plt.subplots()[1].xaxis.label.get_size() == 22
    top, bottom = CanvasSplit().top, CanvasSplit().bottom
    assert label_size(top) == label_size(bottom) == 22


def test_a_style_by_name_does_not_inherit_from_the_session():
    alone = Canvas(style="root")
    set_style("nab")
    c = Canvas(style="root")
    assert label_size(c) == label_size(alone)
    with c._context():
        assert mpl.rcParams["font.family"] == mpl.rcParamsDefault["font.family"]
    assert mpl.rcParams["font.family"] == ["serif"]


def test_changes_and_replacement():
    set_style("nab", {"axes.labelsize": 30})
    assert label_size(Canvas()) == 30
    set_style("default", {"axes.linewidth": 3})
    assert mpl.rcParams["font.family"] == mpl.rcParamsDefault["font.family"]
    assert mpl.rcParams["axes.linewidth"] == 3
    assert label_size(Canvas()) == 12


@pytest.mark.parametrize("arguments, error", [
    (("unknown",), ValueError),
    (("nab", {"no.such.key": 1}), KeyError),
    (("nab", {"font.size": "big"}), ValueError),
])
def test_errors_change_nothing(arguments, error):
    set_style("root")
    before = dict(mpl.rcParams)
    with pytest.raises(error):
        set_style(*arguments)
    assert dict(mpl.rcParams) == before


def test_color_map_of_the_style():
    def draw(**kwargs):
        return Canvas().draw(Function2D(lambda x, y: x + y, 0, 1, 0, 1, nx=5, ny=5, **kwargs))

    assert draw().get_cmap().name == "viridis"
    set_style("nab")
    assert draw().get_cmap().name == "nab"
    assert draw(cmap="plasma").get_cmap().name == "plasma"


def test_pads_of_a_split_still_touch():
    set_style("nab")
    split = CanvasSplit()
    split.figure.canvas.draw()
    top, bottom = split.axes
    assert np.isclose(top.get_position().y0, bottom.get_position().y1)


def test_tight_layout_does_not_warn(recwarn):
    set_style("nab")
    Canvas().tight_layout()
    assert not recwarn.list
