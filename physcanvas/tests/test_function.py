import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from physcanvas import Function


def line(x, a, b):
    return a * x + b


def test_function_without_parameters():
    f = Function(np.sin, 0.0, np.pi, npoints=11)
    x, y = f.sample()
    assert x.shape == (11,)
    np.testing.assert_allclose(y, np.sin(x))


def test_function_with_parameters():
    f = Function(line, 0.0, 2.0, parameters=[2.0, 1.0], npoints=5)
    x, y = f.sample()
    np.testing.assert_allclose(y, 2.0 * x + 1.0)
    assert f.parameters == (2.0, 1.0)


def test_function_chainable_parameter_updates():
    f = Function(line, 0.0, 1.0, parameters=[1.0, 0.0])
    assert f.set_parameters([2.0, 3.0]) is f
    assert f.set_parameter(0, 4.0) is f
    assert f.parameters == (4.0, 3.0)


def test_function_npoints_and_range_are_chainable():
    f = Function(np.sin, 0.0, 1.0)
    assert f.npoints(25) is f
    assert f.x_range(-1.0, 2.0) is f
    assert f.n_points == 25
    assert f.xmin == -1.0
    assert f.xmax == 2.0


def test_function_style_and_draw():
    f = (
        Function(line, 0.0, 1.0, parameters=[2.0, 1.0])
        .line_color("red")
        .line_style("--")
        .line_width(3.0)
        .alpha(0.5)
        .set_label("Fit")
    )
    fig, ax = plt.subplots()
    artist = f.draw(ax)
    assert artist.get_color() == "red"
    assert artist.get_linestyle() == "--"
    assert artist.get_linewidth() == 3.0
    assert artist.get_alpha() == 0.5
    assert artist.get_label() == "Fit"
    plt.close(fig)


def test_constant_function_is_broadcast():
    f = Function(lambda x: 3.0, 0.0, 1.0, npoints=4)
    x, y = f.sample()
    np.testing.assert_allclose(y, np.full_like(x, 3.0))


@pytest.mark.parametrize("npoints", [0, 1, -2, 2.5, True])
def test_invalid_npoints(npoints):
    with pytest.raises(ValueError, match="npoints"):
        Function(np.sin, 0.0, 1.0, npoints=npoints)


def test_invalid_range():
    with pytest.raises(ValueError, match="xmax"):
        Function(np.sin, 1.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        Function(np.sin, 0.0, np.inf)


def test_non_callable_rejected():
    with pytest.raises(TypeError, match="callable"):
        Function(3.0, 0.0, 1.0)


def test_bad_parameter_index():
    f = Function(line, 0.0, 1.0, parameters=[1.0, 0.0])
    with pytest.raises(IndexError):
        f.set_parameter(2, 5.0)


def test_wrong_model_output_shape_rejected():
    f = Function(lambda x: np.array([1.0, 2.0]), 0.0, 1.0, npoints=3)
    with pytest.raises(ValueError, match="same shape"):
        f.sample()


def test_nonfinite_model_output_rejected():
    f = Function(lambda x: np.full_like(x, np.nan), 0.0, 1.0)
    with pytest.raises(ValueError, match="non-finite"):
        f.sample()
