"""GraphErrors with symmetric and asymmetric errors."""
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from physcanvas import Canvas, GraphErrors


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_asymmetric_errors_are_drawn_low_and_high():
    g = GraphErrors([1, 2, 3], [5, 5, 5], yerr=[[0.5, 0.5, 0.5], [2, 2, 2]])
    c = Canvas()
    c.draw(g)
    segments = c.axes.collections[0].get_segments()
    lows = [s[0][1] for s in segments]
    highs = [s[1][1] for s in segments]
    np.testing.assert_allclose(lows, 4.5)
    np.testing.assert_allclose(highs, 7)


def test_two_points_with_one_value_each_are_symmetric():
    assert GraphErrors([1, 2], [1, 2], yerr=[0.1, 0.2]).yerr.shape == (2,)


@pytest.mark.parametrize("errors", [[[0.1, 0.2]], np.ones((3, 3)), [[0.1, -0.2, 0.1], [0.1, 0.1, 0.1]]])
def test_invalid_errors_are_rejected(errors):
    with pytest.raises(ValueError, match="low, high"):
        GraphErrors([1, 2, 3], [1, 2, 3], yerr=errors)
