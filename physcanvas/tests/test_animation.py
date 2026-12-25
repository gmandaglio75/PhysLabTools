"""Canvas.update and Canvas.animate."""
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from physcanvas import Canvas, animation, canvas


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture
def jupyter(monkeypatch):
    """Record what Jupyter would show."""
    display = pytest.importorskip("IPython.display")
    calls = []
    monkeypatch.setattr(animation, "is_inline", lambda: True)
    monkeypatch.setattr(canvas, "is_inline", lambda: True)
    monkeypatch.setattr(display, "display", lambda obj: calls.append(obj))
    monkeypatch.setattr(display, "clear_output", lambda wait: calls.append("clear"))
    return calls


def test_update_draws_the_current_content():
    c = Canvas()
    line, = c.axes.plot([0, 1], [0, 1])
    assert c.update()
    before = np.asarray(c.figure.canvas.buffer_rgba()).copy()
    line.set_ydata([1, 0])
    assert c.update()
    assert not np.array_equal(before, np.asarray(c.figure.canvas.buffer_rgba()))


def test_update_ends_when_the_window_is_closed():
    c = Canvas()
    assert c.update()
    plt.close(c.figure)  # as the button of the window does
    assert not c.update()
    c.cd()               # opens it again
    assert c.update()


def test_show_does_not_reopen_a_closed_window(monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(1))
    c = Canvas()
    c.update()
    c.show()
    plt.close(c.figure)
    c.show()
    assert shown == [1] and plt.get_fignums() == []


def test_update_shows_the_window_only_once(monkeypatch):
    """Otherwise it would come to the front at every update."""
    class Window(animation.FigureManagerBase):
        pass

    shown, waited = [], []
    c = Canvas()
    c.figure.canvas.manager.__class__ = Window
    monkeypatch.setattr(plt, "show", lambda **kwargs: shown.append(kwargs))
    monkeypatch.setattr(c.figure.canvas, "start_event_loop", waited.append)
    c.update(0.2)
    c.update(0)
    assert shown == [{"block": False}]
    assert waited[0] == 0.2 and waited[1] > 0


@pytest.mark.parametrize("pause", [-1, float("nan"), float("inf"), True])
def test_update_rejects_a_wrong_pause(pause):
    with pytest.raises(ValueError):
        Canvas().update(pause)


def test_update_in_jupyter_replaces_the_figure(jupyter):
    c = Canvas()
    assert c.update(0) and c.update(0)
    assert jupyter == [c.figure, "clear"] * 2


def test_each_frame_is_drawn_once_and_in_order(tmp_path):
    values = []
    anim = Canvas().animate(values.append, [3, 1, 2])
    anim.save(tmp_path / "a.gif")
    assert values == [3, 1, 2]


def test_gif_has_all_the_frames(tmp_path):
    c = Canvas(width=300, height=200)
    c.x_range(0, 5)
    anim = c.animate(lambda i: c.graph([i], [0]), 5, interval=100)
    anim.save(tmp_path / "a.gif")
    with Image.open(tmp_path / "a.gif") as gif:
        assert gif.n_frames == 5
        assert gif.info["duration"] == 100
        assert gif.size == (300, 200)


def test_frames_use_the_style_of_the_canvas(tmp_path):
    sizes = []
    c = Canvas(style="lecture")
    c.animate(lambda i: sizes.append(mpl.rcParams["font.size"]), 1).save(tmp_path / "a.gif")
    assert sizes == [14]


def test_animation_in_jupyter(jupyter):
    c = Canvas(width=300, height=200)
    anim = c.animate(lambda i: c.graph([i], [0]), 2)
    assert plt.get_fignums() == []
    assert anim._repr_html_().startswith('<img src="data:image/gif;base64,R0lG')
    c.show()
    assert jupyter == [anim]


@pytest.mark.filterwarnings("ignore:Animation was deleted")
def test_animate_rejects_wrong_arguments():
    c = Canvas()
    with pytest.raises(TypeError):
        c.animate(None, 3)
    with pytest.raises(ValueError):
        c.animate(print, 0)
    with pytest.raises(ValueError):
        c.animate(print, 3, interval=0)
