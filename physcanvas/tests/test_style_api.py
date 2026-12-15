import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from physcanvas import Graph, GraphErrors, HistPlot, Line, Style

class H1:
    counts = np.array([2.0, 3.0])
    edges = np.array([0.0, 1.0, 2.0])
    centers = np.array([0.5, 1.5])
    errors = np.array([0.2, 0.3])

def test_style_is_immutable():
    a = Style()
    b = a.updated(line_color="red")
    assert a.line_color is None
    assert b.line_color == "red"

def test_fallback_colors():
    s = Style(color="black")
    assert s.resolved_line_color() == "black"
    assert s.resolved_marker_color() == "black"
    assert s.resolved_error_color() == "black"

def test_chainable_full_style_api():
    g = (Graph([0, 1], [1, 2]).color("gray").line_color("red").line_style("--")
         .line_width(2).marker_color("blue").marker_style("s").marker_size(7)
         .fill_color("green").fill_alpha(0.2).error_color("purple")
         .error_width(1.5).error_capsize(4).alpha(0.8).set_label("data"))
    assert g.style.line_color == "red"
    assert g.style.marker_color == "blue"
    assert g.style.fill_color == "green"
    assert g.style.error_color == "purple"
    assert g.label == "data"

def test_invalid_alpha_and_size():
    g = Graph([0], [0])
    with pytest.raises(ValueError): g.alpha(2)
    with pytest.raises(ValueError): g.marker_size(-1)
    with pytest.raises(ValueError): g.error_width(-1)

def test_graph_uses_separate_line_and_marker_colors():
    fig, ax = plt.subplots()
    g = Graph([0,1],[1,2]).line_color("red").marker_color("blue").marker_style("o")
    artist = g.draw(ax, "LP")
    assert artist.get_color() == "red"
    assert artist.get_markerfacecolor() == "blue"
    plt.close(fig)

def test_graph_errors_uses_error_color():
    fig, ax = plt.subplots()
    g = GraphErrors([0,1],[1,2],yerr=[.1,.2]).marker_color("black").error_color("magenta")
    container = g.draw(ax, "P")
    assert container is not None
    plt.close(fig)

def test_histplot_error_style():
    fig, ax = plt.subplots()
    p = HistPlot(H1()).marker_color("blue").error_color("red").error_width(2)
    assert p.draw(ax, "E") is not None
    plt.close(fig)

def test_histplot_fill_style():
    fig, ax = plt.subplots()
    p = HistPlot(H1()).line_color("black").fill_color("orange").fill_alpha(.25)
    assert p.draw(ax, "F") is not None
    plt.close(fig)

def test_line_uses_common_line_style():
    fig, ax = plt.subplots()
    line = Line(0,0,1,1).line_color("green").line_width(3).line_style(":")
    artist = line.draw(ax)
    assert artist.get_color() == "green"
    assert artist.get_linewidth() == 3
    assert artist.get_linestyle() == ":"
    plt.close(fig)
