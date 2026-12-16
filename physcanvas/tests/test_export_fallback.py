import sys
import types

import pytest

from physcanvas import Canvas, export_html


def test_html_falls_back_to_an_image_when_mpld3_fails(tmp_path, monkeypatch):
    def fail(figure):
        raise AttributeError("incompatible versions")

    monkeypatch.setitem(sys.modules, "mpld3", types.SimpleNamespace(fig_to_html=fail))
    with Canvas("test") as c:
        c.graph([0, 1], [0, 1])
        with pytest.warns(RuntimeWarning, match="static image"):
            path = export_html(c, tmp_path / "plot")
    assert "data:image/png;base64" in path.read_text(encoding="utf-8")
