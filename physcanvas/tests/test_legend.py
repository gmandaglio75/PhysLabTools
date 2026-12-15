import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from physcanvas import Canvas, Graph, Legend


def test_legend_is_chainable():
    legend = (Legend().position("upper left").columns(2).font_size(11)
              .frame(False).title("Objects").alpha(0.7))
    kwargs = legend.matplotlib_kwargs()
    assert kwargs == {
        "loc": "upper left", "ncol": 2, "frameon": False,
        "fontsize": 11.0, "title": "Objects", "framealpha": 0.7,
    }


def test_legend_add_drawable_uses_object_label():
    graph = Graph([0, 1], [1, 2]).set_label("Data")
    legend = Legend().add(graph)
    assert legend.entries[0][1] == "Data"


def test_legend_add_explicit_label():
    graph = Graph([0, 1], [1, 2])
    legend = Legend().add(graph, "Measurement", "PE")
    assert legend.entries[0] == (graph, "Measurement", "PE")


def test_legend_add_requires_label():
    with pytest.raises(ValueError, match="label"):
        Legend().add(Graph([0], [1]))


def test_invalid_legend_settings():
    with pytest.raises(ValueError): Legend().columns(0)
    with pytest.raises(ValueError): Legend().font_size(0)
    with pytest.raises(ValueError): Legend().alpha(2)


def test_canvas_legend_legacy_kwargs_still_work():
    with Canvas() as c:
        c.draw(Graph([0,1],[1,2]).set_label("Data"))
        result = c.legend(loc="upper left", frameon=False)
        assert result is not None


def test_canvas_legend_with_legend_object():
    with Canvas() as c:
        graph = Graph([0,1],[1,2]).set_label("Data")
        c.draw(graph)
        legend = Legend().position("upper left").frame(False)
        result = c.legend(legend)
        assert result is not None
        assert result._loc == 2  # Matplotlib code for upper left
        assert not result.get_frame_on()


def test_canvas_legend_explicit_entries():
    with Canvas() as c:
        data = Graph([0,1],[1,2]).set_label("Data")
        fit = Graph([0,1],[1,1.5]).set_label("Fit")
        c.draw(data)
        c.draw(fit)
        legend = Legend().add(fit, "Model", "L").add(data, "Points", "P")
        result = c.legend(legend)
        labels = [text.get_text() for text in result.get_texts()]
        assert labels == ["Model", "Points"]


def test_explicit_entry_must_have_drawn_artist():
    with Canvas() as c:
        graph = Graph([0,1],[1,2]).set_label("Data")
        legend = Legend().add(graph)
        with pytest.raises(ValueError, match="drawn"):
            c.legend(legend)
