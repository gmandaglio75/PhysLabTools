"""Tests for physcanvas 0.3.0 new features."""
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# SystematicBandPlot
# ---------------------------------------------------------------------------

class TestSystematicBandPlot:
    @staticmethod
    def _make_band():
        """Build a minimal duck-typed SystematicBand."""
        from physanalysis import Histogram1D
        from physanalysis.systematics import SystematicBand

        edges = np.linspace(0, 10, 11)
        nom = Histogram1D(counts=np.full(10, 100.0), edges=edges)
        up  = Histogram1D(counts=np.full(10, 110.0), edges=edges)
        dn  = Histogram1D(counts=np.full(10,  90.0), edges=edges)
        band = SystematicBand(nom)
        band.add("JES", up, dn)
        return band

    def test_basic_draw(self):
        from physcanvas.syst_band import SystematicBandPlot
        band = self._make_band()
        fig, ax = plt.subplots()
        artist = SystematicBandPlot(band).draw(ax)
        assert artist is not None
        plt.close(fig)

    def test_missing_attr_raises(self):
        from physcanvas.syst_band import SystematicBandPlot
        with pytest.raises(TypeError, match="_nominal"):
            SystematicBandPlot(object())

    def test_on_canvas(self):
        from physcanvas import Canvas
        from physcanvas.syst_band import SystematicBandPlot
        band = self._make_band()
        with Canvas("syst test") as c:
            c.draw(SystematicBandPlot(band).color("gray").fill_alpha(0.3))


# ---------------------------------------------------------------------------
# ScanPlot
# ---------------------------------------------------------------------------

class TestScanPlot:
    @staticmethod
    def _parabola():
        x = np.linspace(-3, 3, 50)
        dnll = x**2 / 2.0
        return x, dnll

    def test_basic_draw(self):
        from physcanvas.scan import ScanPlot
        x, dnll = self._parabola()
        fig, ax = plt.subplots()
        artist = ScanPlot(x, dnll).draw(ax)
        assert artist is not None
        plt.close(fig)

    def test_shape_mismatch(self):
        from physcanvas.scan import ScanPlot
        with pytest.raises(ValueError, match="same shape"):
            ScanPlot(np.ones(5), np.ones(6))

    def test_on_canvas(self):
        from physcanvas import Canvas
        from physcanvas.scan import ScanPlot
        x, dnll = self._parabola()
        with Canvas("scan") as c:
            c.draw(ScanPlot(x, dnll).color("steelblue"))
            c.y_range(0, 10)


# ---------------------------------------------------------------------------
# ParameterScan
# ---------------------------------------------------------------------------

class TestParameterScan:
    @staticmethod
    def _make_unbinned_fit():
        """Return a simple converged UnbinnedFit."""
        from physanalysis import UnbinnedFit
        rng = np.random.default_rng(42)
        data = rng.normal(2.0, 0.5, 500)
        fit = UnbinnedFit(
            lambda x, mu, sigma: np.exp(-0.5 * ((x - mu) / sigma)**2),
            data, p0=[1.5, 0.8],
            xmin=data.min() - 0.5,
            xmax=data.max() + 0.5,
            parameter_names=["mu", "sigma"],
        ).run()
        return fit

    def test_from_fit(self):
        from physcanvas.scan import ParameterScan
        fit = self._make_unbinned_fit()
        scan = ParameterScan.from_fit(fit, parameter=0, n_points=30, compute_intervals=True)
        assert scan.x.shape == (30,)
        assert scan.delta_nll_2.shape == (30,)
        assert float(np.min(scan.delta_nll_2)) < 0.5

    def test_interval_attributes(self):
        from physcanvas.scan import ParameterScan
        fit = self._make_unbinned_fit()
        scan = ParameterScan.from_fit(fit, parameter=0, n_points=40, compute_intervals=True)
        # Both intervals should be set
        assert scan.interval_1sigma is not None
        lo, hi = scan.interval_1sigma
        assert lo < float(fit.parameters[0]) < hi

    def test_from_arrays(self):
        from physcanvas.scan import ParameterScan
        x = np.linspace(0, 4, 40)
        dnll = (x - 2.0)**2 / 2.0
        scan = ParameterScan.from_arrays(x, dnll, best_val=2.0)
        fig, ax = plt.subplots()
        scan.draw(ax)
        plt.close(fig)

    def test_draw_on_canvas(self):
        from physcanvas import Canvas
        from physcanvas.scan import ParameterScan
        x = np.linspace(0, 4, 30)
        dnll = (x - 2.0)**2 / 2.0
        with Canvas("profile") as c:
            c.draw(ParameterScan.from_arrays(x, dnll, best_val=2.0,
                                              lower_1s=1.0, upper_1s=3.0))
            c.x_title("μ")
            c.y_title("−2 Δ ln L")
            c.y_range(0, 9)


# ---------------------------------------------------------------------------
# ScanAnimation
# ---------------------------------------------------------------------------

class TestScanAnimation:
    @staticmethod
    def _make_scans(n=5):
        rng = np.random.default_rng(1)
        scans = []
        for _ in range(n):
            x = np.linspace(0, 4, 20)
            center = rng.normal(2.0, 0.2)
            dnll = (x - center)**2 / 2.0
            scans.append((x, dnll))
        return scans

    def test_repr(self):
        from physcanvas.scan import ScanAnimation
        sa = ScanAnimation(self._make_scans(10), title="test")
        assert "10" in repr(sa)

    def test_empty_raises(self):
        from physcanvas.scan import ScanAnimation
        with pytest.raises(ValueError, match="non-empty"):
            ScanAnimation([])

    def test_to_gif(self):
        pytest.importorskip("PIL")
        from physcanvas.scan import ScanAnimation
        sa = ScanAnimation(self._make_scans(4), fps=4)
        with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp:
            path = tmp.name
        try:
            sa.to_gif(path, max_frames=4)
            assert Path(path).stat().st_size > 100
        finally:
            Path(path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# HistWidget
# ---------------------------------------------------------------------------

class TestHistWidget:
    @staticmethod
    def _make_hist():
        from physanalysis import Histogram1D
        rng = np.random.default_rng(7)
        return Histogram1D(rng.exponential(1, 2000), bins=40, range=(0, 8))

    def test_to_canvas(self):
        from physcanvas import Canvas
        from physcanvas.interactive import HistWidget
        h = self._make_hist()
        widget = HistWidget(h, title="test")
        c = widget.to_canvas(rebin=2, log_y=False)
        assert isinstance(c, Canvas)
        c.close()

    def test_to_canvas_log(self):
        from physcanvas.interactive import HistWidget
        h = self._make_hist()
        c = HistWidget(h).to_canvas(log_y=True)
        assert c.axes.get_yscale() == "log"
        c.close()

    def test_rebin_valid(self):
        from physcanvas.interactive import HistWidget
        h = self._make_hist()
        c = HistWidget(h).to_canvas(rebin=4)
        # 40 bins / 4 = 10 bins
        hp = c.axes.containers  # stairs artist
        c.close()

    def test_missing_attr_raises(self):
        from physcanvas.interactive import HistWidget
        with pytest.raises(TypeError, match="counts"):
            HistWidget(object())

    def test_repr(self):
        from physcanvas.interactive import HistWidget
        h = self._make_hist()
        r = repr(HistWidget(h))
        assert "40" in r

    def test_x_range(self):
        from physcanvas.interactive import HistWidget
        h = self._make_hist()
        c = HistWidget(h).to_canvas(x_min=1.0, x_max=5.0)
        lo, hi = c.axes.get_xlim()
        assert abs(lo - 1.0) < 0.5
        assert abs(hi - 5.0) < 0.5
        c.close()


# ---------------------------------------------------------------------------
# PullPlot
# ---------------------------------------------------------------------------

class TestPullPlot:
    def test_basic_draw(self):
        from physcanvas.pull_plot import PullPlot
        fig, ax = plt.subplots()
        pp = PullPlot(["mu", "sigma"], [0.1, -0.3], errors=[0.05, 0.08])
        artist = pp.draw(ax)
        assert artist is not None
        plt.close(fig)

    def test_mismatched_lengths(self):
        from physcanvas.pull_plot import PullPlot
        with pytest.raises(ValueError, match="same length"):
            PullPlot(["a", "b"], [0.1, 0.2, 0.3])

    def test_mismatched_errors(self):
        from physcanvas.pull_plot import PullPlot
        with pytest.raises(ValueError, match="same length"):
            PullPlot(["a"], [0.1], errors=[0.1, 0.2])

    def test_from_toy_study(self):
        from physcanvas.pull_plot import PullPlot
        from physanalysis import Fit
        from physanalysis.toys import ToyStudy

        rng = np.random.default_rng(99)
        x = np.linspace(0, 4, 20)

        def factory(counts):
            return Fit(
                lambda x, a, b: a * x + b,
                x, counts, yerr=np.sqrt(counts + 1),
                p0=[1.0, 0.0],
                parameter_names=["a", "b"],
            )

        def gen():
            return rng.poisson(x + 1.0).astype(float)

        study = ToyStudy(factory, gen, n_toys=30,
                         true_values=[1.0, 1.0],
                         parameter_names=["a", "b"]).run()

        pp = PullPlot.from_toy_study(study)
        assert len(pp.names) == 2
        assert len(pp.pulls) == 2

        fig, ax = plt.subplots()
        pp.draw(ax, option="PS")
        plt.close(fig)

    def test_from_fit(self):
        from physcanvas.pull_plot import PullPlot
        from physanalysis import Fit
        x = np.linspace(0, 5, 20)
        y = 2.0 * x + 1.0
        dy = np.full_like(y, 0.2)
        fit = Fit(lambda x, a, b: a * x + b, x, y, yerr=dy, p0=[1.0, 0.0]).run()
        pp = PullPlot.from_fit(fit, true_values=[2.0, 1.0])
        assert len(pp.names) == 2
        assert np.all(np.isfinite(pp.pulls))

    def test_on_canvas(self):
        from physcanvas import Canvas
        from physcanvas.pull_plot import PullPlot
        with Canvas("pulls", height=300) as c:
            c.draw(PullPlot(
                ["JES", "bTag", "lumi"],
                [0.1, -0.4, 0.05],
                errors=[0.1, 0.1, 0.1],
            ))


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

class TestExport:
    def test_export_svg(self):
        from physcanvas import Canvas
        from physcanvas.export import export_svg
        with Canvas("svg test") as c:
            with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as tmp:
                path = tmp.name
            try:
                export_svg(c, path)
                assert Path(path).stat().st_size > 100
                content = Path(path).read_text()
                assert "<svg" in content
            finally:
                Path(path).unlink(missing_ok=True)

    def test_export_html_fallback(self):
        from physcanvas import Canvas
        from physcanvas.export import export_html
        with Canvas("html test") as c:
            with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
                path = tmp.name
            try:
                export_html(c, path, interactive=False)
                content = Path(path).read_text()
                assert "<!DOCTYPE html>" in content
                assert "data:image/png;base64" in content
            finally:
                Path(path).unlink(missing_ok=True)

    def test_export_multi(self):
        from physcanvas import Canvas
        from physcanvas.export import export_multi
        with Canvas("multi") as c:
            with tempfile.TemporaryDirectory() as d:
                stem = Path(d) / "figure"
                paths = export_multi(c, stem, formats=["png", "svg"])
                for p in paths:
                    assert p.exists()
                    assert p.stat().st_size > 100

    def test_export_bad_object(self):
        from physcanvas.export import export_svg
        with pytest.raises(TypeError):
            export_svg("not_a_canvas", "out.svg")

    def test_export_adds_extension(self):
        from physcanvas import Canvas
        from physcanvas.export import export_svg
        with Canvas("ext test") as c:
            with tempfile.TemporaryDirectory() as d:
                # Pass path without extension
                path = Path(d) / "figure"
                result = export_svg(c, path)
                assert result.suffix == ".svg"
                assert result.exists()
