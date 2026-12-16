"""Draw methods and the active canvas of physcanvas."""
import pytest

from physanalysis import Graph1D, Histogram1D, gaus

pc = pytest.importorskip("physcanvas")
if not hasattr(pc, "active_canvas"):
    pytest.skip("requires physcanvas 0.4.0", allow_module_level=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture
def h():
    return Histogram1D(counts=[1, 4, 2], edges=[0, 1, 2, 3])


def drawables(h):
    return [h, Graph1D([0, 1, 2], [1, 3, 2]), gaus(0, 3, [4, 1.5, 0.5])]


def test_draw_uses_the_active_canvas(h):
    c = pc.Canvas("c").x_title("mass")
    for item in drawables(h):
        assert item.Draw() is c.axes
    assert len(plt.get_fignums()) == 1
    assert c.axes.get_xlabel() == "mass"


def test_draw_replaces_and_same_adds(h):
    c = pc.Canvas()
    f = gaus(0, 3, [4, 1.5, 0.5])
    f.Draw()
    f.Draw("same")
    assert len(c.axes.lines) == 2
    f.Draw()
    assert len(c.axes.lines) == 1


def test_colors_restart_after_replacement():
    c = pc.Canvas()
    g = Graph1D([0, 1, 2], [1, 3, 2])
    first = g.Draw().lines[0].get_color()
    assert g.Draw("same").lines[-1].get_color() != first
    assert g.Draw().lines[0].get_color() == first
    assert c.axes is g.Draw()


def test_without_a_canvas_each_draw_opens_a_figure(h):
    for item in drawables(h):
        ax = item.Draw()
        assert item.Draw("same") is ax
    assert len(plt.get_fignums()) == 3


def test_explicit_target_never_clears(h):
    c = pc.Canvas()
    other = plt.figure().add_subplot()
    f = gaus(0, 3, [4, 1.5, 0.5])
    f.Draw(ax=c)
    assert f.Draw(ax=c) is c.axes and len(c.axes.lines) == 2
    c.cd()
    assert f.Draw(ax=other) is other and len(c.axes.lines) == 2


def test_pads_and_split(h):
    c = pc.Canvas().Divide(2, 1)
    left = h.Draw("E")
    c.cd(2)
    assert h.Draw() is not left and left.has_data()
    with pc.CanvasSplit() as (top, bottom):
        assert h.Draw() is top.axes
        bottom.cd()
        assert h.Draw() is bottom.axes and top.axes.has_data()


def test_palette_and_legend_of_the_canvas(h):
    c = pc.Canvas(palette="okabe_ito")
    g = Graph1D([0, 1, 2], [1, 3, 2])
    g.Draw(label="a")
    g.Draw("same", label="b")
    colors = [line.get_color() for line in c.axes.lines[:2]]
    assert colors == pc.Palette.colors("okabe_ito")[:2]
    assert [t.get_text() for t in c.axes.get_legend().get_texts()] == ["a", "b"]


def test_invalid_draw_leaves_the_canvas_unchanged(h):
    c = pc.Canvas()
    h.Draw()
    with pytest.raises(ValueError):
        Graph1D([0, 1], [0, 1]).Draw("C")
    with pytest.raises(RuntimeError):
        gaus(0, 1).Draw()  # parameters not set
    assert c.axes.has_data()


def test_older_physcanvas(h, monkeypatch):
    monkeypatch.delattr(pc, "active_canvas")
    c = pc.Canvas()
    assert h.Draw() is not c.axes
