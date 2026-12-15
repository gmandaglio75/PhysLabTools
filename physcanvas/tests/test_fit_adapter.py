import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from physcanvas import Function


def line(x, a, b):
    return a*x + b


class FakeFit:
    model = staticmethod(line)
    parameters = np.array([2.0, 1.0])
    x = np.array([1.0, 2.0, 4.0])


def test_from_fit_explicit_range():
    f = Function.from_fit(FakeFit(), 0.0, 5.0, npoints=6, label="Fit")
    assert f.parameters == (2.0, 1.0)
    assert f.xmin == 0.0
    assert f.xmax == 5.0
    assert f.label == "Fit"
    x, y = f.sample()
    np.testing.assert_allclose(y, line(x, 2.0, 1.0))


def test_from_fit_infers_range_from_x():
    f = Function.from_fit(FakeFit())
    assert f.xmin == 1.0
    assert f.xmax == 4.0


def test_from_fit_remains_chainable():
    f = Function.from_fit(FakeFit()).line_color("red").line_width(3)
    fig, ax = plt.subplots()
    artist = f.draw(ax)
    assert artist.get_color() == "red"
    assert artist.get_linewidth() == 3
    plt.close(fig)


def test_adapter_does_not_require_physanalysis_type():
    # Any object satisfying the interface is accepted: this is intentional.
    assert isinstance(Function.from_fit(FakeFit()), Function)


def test_from_fit_requires_model():
    class Bad:
        parameters = [1]
    with pytest.raises(TypeError, match="model"):
        Function.from_fit(Bad(), 0, 1)


def test_from_fit_requires_parameters():
    class Bad:
        model = staticmethod(lambda x: x)
    with pytest.raises(TypeError, match="parameters"):
        Function.from_fit(Bad(), 0, 1)


def test_from_fit_requires_range_without_x():
    class Minimal:
        model = staticmethod(line)
        parameters = [1, 0]
    with pytest.raises(ValueError, match="xmin and xmax"):
        Function.from_fit(Minimal())
