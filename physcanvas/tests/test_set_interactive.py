"""set_interactive switches Matplotlib's interactive mode."""
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pytest

import physcanvas
from physcanvas import Canvas, set_interactive


@pytest.fixture(autouse=True)
def restore_mode():
    was = plt.isinteractive()
    plt.close("all")
    yield
    plt.close("all")
    plt.interactive(was)


def test_switches_on_and_off():
    set_interactive(True)
    assert plt.isinteractive()
    set_interactive(False)
    assert not plt.isinteractive()


def test_default_is_on():
    plt.ioff()
    set_interactive()
    assert plt.isinteractive()


def test_existing_figures_are_shown(monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda **kwargs: calls.append(kwargs))
    set_interactive(True)
    assert calls == []
    Canvas("a")
    set_interactive(True)
    assert calls == [{"block": False}]


def test_exported():
    assert "set_interactive" in physcanvas.__all__
