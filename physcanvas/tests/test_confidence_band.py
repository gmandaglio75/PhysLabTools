import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from physcanvas import ConfidenceBand


class FakeFit:
    x = np.array([0.0, 1.0, 2.0])

    def confidence_band(self, x=None, *, level=0.682689492, **kwargs):
        x = self.x if x is None else np.asarray(x, dtype=float)
        expected = 2.0*x + 1.0
        error = np.full_like(x, 0.5*level)
        return x, expected, expected-error, expected+error


def test_direct_confidence_band():
    b = ConfidenceBand([0,1,2], [0,1,2], [1,2,3], expected=[0.5,1.5,2.5])
    np.testing.assert_allclose(b.expected, [0.5,1.5,2.5])


def test_from_fit_infers_range():
    b = ConfidenceBand.from_fit(FakeFit(), npoints=11)
    assert b.x.shape == (11,)
    assert b.x[0] == 0.0
    assert b.x[-1] == 2.0


def test_from_fit_explicit_range_and_level():
    b = ConfidenceBand.from_fit(FakeFit(), -1, 3, npoints=5, confidence_level=0.95)
    assert b.x[0] == -1
    assert b.x[-1] == 3
    np.testing.assert_allclose(b.upper-b.expected, 0.5*0.95)


def test_band_style_and_draw():
    b = (ConfidenceBand.from_fit(FakeFit(), npoints=5, label="68% confidence")
         .fill_color("red").fill_alpha(0.2).line_color("darkred").line_width(2).edges())
    fig, ax = plt.subplots()
    polygon = b.draw(ax)
    assert polygon.get_label() == "68% confidence"
    assert len(ax.lines) == 2
    plt.close(fig)


def test_option_l_draws_edges():
    b = ConfidenceBand.from_fit(FakeFit(), npoints=5)
    fig, ax = plt.subplots()
    b.draw(ax, option="L")
    assert len(ax.lines) == 2
    plt.close(fig)


def test_duck_typing_no_physanalysis_requirement():
    assert isinstance(ConfidenceBand.from_fit(FakeFit()), ConfidenceBand)


def test_invalid_bounds():
    with pytest.raises(ValueError, match="upper"):
        ConfidenceBand([0,1], [1,2], [0,3])


def test_invalid_level():
    with pytest.raises(ValueError, match="confidence_level"):
        ConfidenceBand.from_fit(FakeFit(), confidence_level=1.0)


def test_missing_confidence_band_method():
    with pytest.raises(TypeError, match="confidence_band"):
        ConfidenceBand.from_fit(object(), 0, 1)


def test_missing_range_and_x():
    class Minimal:
        def confidence_band(self, **kwargs):
            return [0,1], [0,1], [0,1], [0,1]
    with pytest.raises(ValueError, match="xmin and xmax"):
        ConfidenceBand.from_fit(Minimal())


def test_bad_fit_return_rejected():
    class Bad:
        x = [0,1]
        def confidence_band(self, **kwargs):
            return 1, 2, 3
    with pytest.raises(ValueError, match="must return"):
        ConfidenceBand.from_fit(Bad())
