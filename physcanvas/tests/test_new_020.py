"""Tests for physcanvas 0.2.0 new features."""
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless

import matplotlib.pyplot as plt
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

class TestPalette:
    def test_default_palette(self):
        from physcanvas import Palette
        p = Palette()
        assert p.name == "okabe_ito"
        assert len(p) == 8

    def test_cycle(self):
        from physcanvas import Palette
        p = Palette("okabe_ito")
        colors = [p.next() for _ in range(10)]
        # 9th color == 1st color (8-color cycle)
        assert colors[8] == colors[0]

    def test_reset(self):
        from physcanvas import Palette
        p = Palette("atlas")
        c1 = p.next()
        p.next()
        p.reset()
        assert p.next() == c1

    def test_index(self):
        from physcanvas import Palette
        p = Palette("wong")
        assert p[0] == p._colors[0]
        assert p[len(p)] == p[0]  # wraps

    def test_available(self):
        from physcanvas import Palette
        names = Palette.available()
        assert "okabe_ito" in names
        assert "atlas" in names
        assert "cms" in names
        assert "minimal" not in names  # minimal is a style, not a palette

    def test_unknown_palette(self):
        from physcanvas import Palette
        with pytest.raises(ValueError, match="Unknown palette"):
            Palette("nonexistent")

    def test_custom_palette(self):
        from physcanvas import Palette
        p = Palette(["red", "blue", "green"])
        assert p.name == "custom"
        assert len(p) == 3
        assert p.next() == "red"

    def test_empty_custom(self):
        from physcanvas import Palette
        with pytest.raises(ValueError):
            Palette([])

    def test_all_named_palettes_cycle(self):
        from physcanvas import Palette
        for name in Palette.available():
            p = Palette(name)
            c = p.next()
            assert isinstance(c, str)
            assert c.startswith("#") or len(c) > 0


# ---------------------------------------------------------------------------
# Style presets
# ---------------------------------------------------------------------------

class TestStylePresets:
    def test_new_presets_exist(self):
        from physcanvas import available_styles
        styles = available_styles()
        assert "atlas" in styles
        assert "cms" in styles
        assert "minimal" in styles

    def test_preset_returns_dict(self):
        from physcanvas import style_preset
        d = style_preset("atlas")
        assert isinstance(d, dict)
        assert "xtick.direction" in d

    def test_unknown_preset(self):
        from physcanvas import style_preset
        with pytest.raises(ValueError, match="Unknown style preset"):
            style_preset("nonexistent_xyz")


# ---------------------------------------------------------------------------
# HistStack
# ---------------------------------------------------------------------------

class TestHistStack:
    def _make_hist(self, counts, edges=None):
        """Minimal histogram duck type."""
        if edges is None:
            edges = np.arange(len(counts) + 1, dtype=float)

        class H:
            pass

        h = H()
        h.counts = np.asarray(counts, dtype=float)
        h.edges = np.asarray(edges, dtype=float)
        h.sumw2 = h.counts.copy()
        return h

    def test_add_and_draw(self):
        from physcanvas import HistStack
        h1 = self._make_hist([10, 20, 30])
        h2 = self._make_hist([5, 15, 25])

        stack = HistStack().add(h1, label="A", color="blue").add(h2, label="B", color="red")
        assert len(stack) == 2

        fig, ax = plt.subplots()
        artists = stack.draw(ax)
        assert len(artists) == 2
        plt.close(fig)

    def test_total(self):
        from physcanvas import HistStack
        h1 = self._make_hist([10, 20])
        h2 = self._make_hist([5, 5])
        stack = HistStack().add(h1).add(h2)
        np.testing.assert_allclose(stack.total, [15, 25])

    def test_incompatible_edges(self):
        from physcanvas import HistStack
        h1 = self._make_hist([10, 20], edges=np.array([0.0, 1.0, 2.0]))
        h2 = self._make_hist([5, 5], edges=np.array([0.0, 1.0, 3.0]))
        with pytest.raises(ValueError, match="identical bin edges"):
            HistStack().add(h1).add(h2)

    def test_empty_stack_raises(self):
        from physcanvas import HistStack
        fig, ax = plt.subplots()
        with pytest.raises(RuntimeError, match="empty"):
            HistStack().draw(ax)
        plt.close(fig)

    def test_missing_attr_raises(self):
        from physcanvas import HistStack
        with pytest.raises(TypeError):
            HistStack().add(object())

    def test_draw_with_error_option(self):
        from physcanvas import HistStack
        h1 = self._make_hist([100, 200, 150])
        stack = HistStack().add(h1, label="MC", color="steelblue")
        fig, ax = plt.subplots()
        stack.draw(ax, option="FE")
        plt.close(fig)


# ---------------------------------------------------------------------------
# EffPlot
# ---------------------------------------------------------------------------

class TestEffPlot:
    def _make_eff(self):
        class E:
            values = np.array([0.9, 0.85, 0.7])
            errors_lo = np.array([0.05, 0.04, 0.06])
            errors_hi = np.array([0.03, 0.04, 0.05])
            centers = np.array([1.5, 2.5, 3.5])
            edges = np.array([1.0, 2.0, 3.0, 4.0])
        return E()

    def test_basic_draw(self):
        from physcanvas.efficiency import EffPlot
        eff = self._make_eff()
        fig, ax = plt.subplots()
        artist = EffPlot(eff).draw(ax)
        assert artist is not None
        plt.close(fig)

    def test_explicit_x(self):
        from physcanvas.efficiency import EffPlot
        eff = self._make_eff()
        x = np.array([1.0, 2.0, 3.0])
        ep = EffPlot(eff, x=x)
        np.testing.assert_allclose(ep._x, x)

    def test_missing_values_raises(self):
        from physcanvas.efficiency import EffPlot
        with pytest.raises(TypeError, match="values"):
            EffPlot(object())

    def test_no_centers_no_edges_no_x_raises(self):
        from physcanvas.efficiency import EffPlot

        class MinimalEff:
            values = np.array([0.9])
            errors_lo = np.array([0.05])
            errors_hi = np.array([0.03])

        with pytest.raises(ValueError, match="x, or an efficiency"):
            EffPlot(MinimalEff())

    def test_physanalysis_integration(self):
        """Round-trip through physanalysis.Efficiency if available."""
        try:
            from physanalysis import Histogram1D, Efficiency
        except ImportError:
            pytest.skip("physanalysis not installed")

        edges = np.linspace(0, 10, 11)
        h_total = Histogram1D(counts=np.full(10, 100.0), edges=edges)
        h_pass  = Histogram1D(counts=np.full(10, 70.0),  edges=edges)
        eff = Efficiency(h_pass, h_total, method="wilson")

        from physcanvas.efficiency import EffPlot
        fig, ax = plt.subplots()
        artist = EffPlot(eff).draw(ax)
        assert artist is not None
        plt.close(fig)


# ---------------------------------------------------------------------------
# StatsBox
# ---------------------------------------------------------------------------

class TestStatsBox:
    def _make_hist(self):
        class H:
            entries = 10000
            mean = 2.5
            std = 1.1
            sumw = 10000.0
            underflow = 0.0
            overflow = 12.0
        return H()

    def _make_fit(self):
        class F:
            chi2 = 15.3
            ndf = 10
            p_value = 0.12
            parameters = np.array([2.5, 0.8])
            errors = np.array([0.05, 0.02])
        return F()

    def test_histogram_box(self):
        from physcanvas.stats_box import StatsBox
        h = self._make_hist()
        box = StatsBox(h, kind="histogram")
        assert any("Entries" in l for l in box._lines)
        assert any("Mean" in l for l in box._lines)

    def test_fit_box(self):
        from physcanvas.stats_box import StatsBox
        fit = self._make_fit()
        box = StatsBox(fit, kind="fit",
                       parameter_names=["mu", "sigma"])
        assert any("χ²" in l for l in box._lines)
        assert any("mu" in l for l in box._lines)

    def test_auto_detect_histogram(self):
        from physcanvas.stats_box import StatsBox
        h = self._make_hist()
        box = StatsBox(h)
        assert any("Entries" in l for l in box._lines)

    def test_auto_detect_fit(self):
        from physcanvas.stats_box import StatsBox
        fit = self._make_fit()
        box = StatsBox(fit)
        assert any("p-value" in l for l in box._lines)

    def test_from_dict(self):
        from physcanvas.stats_box import StatsBox
        box = StatsBox.from_dict({"Entries": 1000, "Mean": 3.14})
        assert any("Entries" in l for l in box._lines)
        assert any("Mean" in l for l in box._lines)

    def test_draw(self):
        from physcanvas.stats_box import StatsBox
        h = self._make_hist()
        fig, ax = plt.subplots()
        artist = StatsBox(h).draw(ax)
        assert artist is not None
        plt.close(fig)

    def test_bad_position(self):
        from physcanvas.stats_box import StatsBox
        with pytest.raises(ValueError, match="position"):
            StatsBox(position="center")

    def test_add_line(self):
        from physcanvas.stats_box import StatsBox
        box = StatsBox()
        box.add_line("custom line")
        assert "custom line" in box._lines

    def test_empty_box_draws_nothing(self):
        from physcanvas.stats_box import StatsBox
        fig, ax = plt.subplots()
        result = StatsBox().draw(ax)
        assert result is None
        plt.close(fig)


# ---------------------------------------------------------------------------
# Function2D
# ---------------------------------------------------------------------------

class TestFunction2D:
    def test_basic_draw(self):
        from physcanvas.function2d import Function2D
        f2d = Function2D(lambda x, y: x**2 + y**2, -3, 3, -3, 3, nx=20, ny=20)
        fig, ax = plt.subplots()
        mesh = f2d.draw(ax)
        assert mesh is not None
        plt.close(fig)

    def test_evaluate_shape(self):
        from physcanvas.function2d import Function2D
        f2d = Function2D(lambda x, y: np.ones_like(x), 0, 1, 0, 1, nx=10, ny=15)
        X, Y, Z = f2d.evaluate()
        assert Z.shape == (15, 10)

    def test_parameters(self):
        from physcanvas.function2d import Function2D
        f2d = Function2D(
            lambda x, y, a: a * (x**2 + y**2),
            -1, 1, -1, 1, parameters=[2.0], nx=10, ny=10,
        )
        _, _, Z = f2d.evaluate()
        assert np.all(Z >= 0)

    def test_bad_range(self):
        from physcanvas.function2d import Function2D
        with pytest.raises(ValueError, match="xmax must be greater"):
            Function2D(lambda x, y: x, 1, 0, 0, 1, nx=5, ny=5)

    def test_non_finite_raises(self):
        from physcanvas.function2d import Function2D
        f2d = Function2D(
            lambda x, y: np.where(x == 0, np.inf, 1.0),
            0, 1, 0, 1, nx=10, ny=10,
        )
        with pytest.raises(ValueError, match="non-finite"):
            f2d.evaluate()

    def test_chainable_config(self):
        from physcanvas.function2d import Function2D
        f2d = (
            Function2D(lambda x, y: x + y, -1, 1, -1, 1, nx=5, ny=5)
            .colormap("plasma")
            .colorbar_title("z")
            .clim(0, 2)
        )
        assert f2d._cmap == "plasma"
        assert f2d._colorbar_label == "z"


# ---------------------------------------------------------------------------
# CanvasSplit
# ---------------------------------------------------------------------------

class TestCanvasSplit:
    def test_context_manager(self):
        from physcanvas.split import CanvasSplit
        with CanvasSplit("test") as (top, bot):
            from physcanvas import Canvas
            assert isinstance(top, Canvas)
            assert isinstance(bot, Canvas)

    def test_shared_x_axis(self):
        from physcanvas.split import CanvasSplit
        cs = CanvasSplit("shared", ratio=0.3)
        # Both axes should share the same x axis
        assert cs.top.axes.get_shared_x_axes().joined(
            cs.top.axes, cs.bottom.axes
        )
        cs.close()

    @staticmethod
    def _labels(split):
        split.figure.canvas.draw()
        top, bottom = split.axes
        return ([t.get_text() for t in top.yaxis.get_ticklabels()],
                [t.get_text() for t in bottom.yaxis.get_ticklabels()])

    def test_overlapping_labels_at_the_shared_edge(self):
        from physcanvas.split import CanvasSplit
        split = CanvasSplit()
        split.top.y_range(0, 10)                 # label 0 on the shared edge
        split.bottom.y_range(-2, 2)              # label 2 on the shared edge
        top, bottom = self._labels(split)
        assert top[0] == "0"                     # the upper pad keeps its label
        assert bottom[-1] == ""                  # the lower pad leaves it out
        assert bottom[0] == "\u22122"           # the others keep their format
        split.close()

    def test_labels_kept_when_far_apart(self):
        from physcanvas.split import CanvasSplit
        split = CanvasSplit(hspace=0.3)
        split.top.y_range(0, 10)
        split.bottom.y_range(-2, 2)
        assert "" not in self._labels(split)[1]
        split.close()

        split = CanvasSplit()
        split.top.y_range(0.5, 10)               # no label near the edge
        split.bottom.y_range(-2.5, 2.5)
        assert "" not in self._labels(split)[1]
        split.close()

    def test_overlap_rechecked_after_log_scale(self):
        from physcanvas.split import CanvasSplit
        split = CanvasSplit()
        split.top.logy()
        split.top.y_range(1, 1000)
        split.bottom.y_range(-2, 2)
        top, bottom = self._labels(split)
        assert bottom[-1] == ""
        split.bottom.y_range(-2.5, 2.5)          # no label near the edge any more
        assert "" not in self._labels(split)[1]
        split.close()

    def test_bad_ratio(self):
        from physcanvas.split import CanvasSplit
        with pytest.raises(ValueError, match="ratio"):
            CanvasSplit(ratio=0.0)
        with pytest.raises(ValueError, match="ratio"):
            CanvasSplit(ratio=1.0)

    def test_save_multiple_formats(self):
        from physcanvas.split import CanvasSplit
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            paths = [os.path.join(d, f"plot.{ext}") for ext in ("png", "pdf")]
            cs = CanvasSplit("multi")
            cs.save(paths)
            for p in paths:
                assert os.path.exists(p), f"Missing: {p}"
            cs.close()

    def test_draw_on_pads(self):
        from physcanvas import HistPlot, HLine
        from physcanvas.split import CanvasSplit

        class H:
            counts = np.array([10.0, 20.0, 15.0])
            edges = np.array([0.0, 1.0, 2.0, 3.0])
            centers = np.array([0.5, 1.5, 2.5])
            errors = np.sqrt(counts)

        with CanvasSplit("draw test") as (top, bot):
            top.draw(HistPlot(H()))
            bot.draw(HLine(1.0).line_style("--"))
            top.y_title("Events")
            bot.y_title("Ratio")
            bot.y_range(0.5, 1.5)


# ---------------------------------------------------------------------------
# Canvas new features
# ---------------------------------------------------------------------------

class TestCanvasNewFeatures:
    def test_palette_auto_color(self):
        from physcanvas import Canvas, Graph, Palette
        import numpy as np
        p = Palette("okabe_ito")
        fig, ax = plt.subplots()
        with Canvas(ax=ax, palette="okabe_ito") as c:
            g1 = Graph(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
            g2 = Graph(np.array([1.0, 2.0]), np.array([2.0, 3.0]))
            c.draw(g1)
            c.draw(g2)
            # Colors should be set now
            assert g1.style.color is not None
            assert g2.style.color is not None
            assert g1.style.color != g2.style.color

    def test_annotate(self):
        from physcanvas import Canvas
        fig, ax = plt.subplots()
        with Canvas(ax=ax) as c:
            c.annotate("ATLAS Simulation", bold=True)
            c.annotate("√s = 13 TeV", y=0.90)
        # No error = success

    def test_save_list(self):
        from physcanvas import Canvas
        with tempfile.TemporaryDirectory() as d:
            paths = [str(Path(d) / f"out.{ext}") for ext in ("png", "pdf")]
            with Canvas("multi-save") as c:
                c.save(paths)
            for p in paths:
                assert Path(p).exists()

    def test_twin_y(self):
        from physcanvas import Canvas, Graph
        import numpy as np
        with Canvas("twin") as c:
            c.draw(Graph(np.array([1.0, 2.0]), np.array([10.0, 20.0])).color("blue"))
            c2 = c.twin_y("Secondary")
            c2.draw(Graph(np.array([1.0, 2.0]), np.array([0.5, 0.8])).color("red"))

    def test_minor_ticks(self):
        from physcanvas import Canvas
        with Canvas("minor") as c:
            c.minor_ticks(True)
            c.minor_ticks(False)
        # No error = success

    def test_canvas_draws_histogram_ducktype(self):
        from physcanvas import Canvas

        class FakeHist:
            counts = np.array([5.0, 10.0, 7.0])
            edges = np.array([0.0, 1.0, 2.0, 3.0])
            centers = np.array([0.5, 1.5, 2.5])
            errors = np.sqrt(counts)

        with Canvas("duck") as c:
            c.draw(FakeHist())   # auto-adapted to HistPlot
