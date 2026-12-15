"""Tests for physanalysis 0.3.0 new features."""
import tempfile
from pathlib import Path

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# GetRandom2D
# ---------------------------------------------------------------------------

class TestGetRandom2D:
    def test_basic_sampling(self):
        from physanalysis import GetRandom2D

        def pdf(x, y):
            return np.exp(-((x - 1.0) ** 2) - ((y - 2.0) ** 2))

        gen = GetRandom2D(pdf, -2, 4, -1, 5, nx=51, ny=51, rng=42)
        x, y = gen.sample(10_000)
        assert x.shape == (10_000,)
        assert y.shape == (10_000,)
        # Means should be close to (1, 2)
        assert abs(float(np.mean(x)) - 1.0) < 0.1
        assert abs(float(np.mean(y)) - 2.0) < 0.1

    def test_callable(self):
        from physanalysis import GetRandom2D

        gen = GetRandom2D(lambda x, y: np.ones_like(x), 0, 1, 0, 1, nx=11, ny=11, rng=0)
        x, y = gen(1000)
        assert np.all((x >= 0) & (x <= 1))
        assert np.all((y >= 0) & (y <= 1))

    def test_bad_pdf(self):
        from physanalysis import GetRandom2D

        with pytest.raises(ValueError, match="zero everywhere"):
            GetRandom2D(lambda x, y: np.zeros_like(x), 0, 1, 0, 1, nx=11, ny=11)

    def test_bad_range(self):
        from physanalysis import GetRandom2D

        with pytest.raises(ValueError):
            GetRandom2D(lambda x, y: np.ones_like(x), 1, 0, 0, 1, nx=11, ny=11)

    def test_negative_size(self):
        from physanalysis import GetRandom2D

        gen = GetRandom2D(lambda x, y: np.ones_like(x), 0, 1, 0, 1, nx=11, ny=11, rng=0)
        with pytest.raises(ValueError):
            gen.sample(0)


# ---------------------------------------------------------------------------
# CompositeModel / ScaledModel
# ---------------------------------------------------------------------------

class TestCompositeModel:
    def test_sum(self):
        from physanalysis.model import CompositeModel, ScaledModel

        def gauss(x, mu, sigma):
            return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

        def flat(x):
            return np.ones_like(x)

        sig = ScaledModel(gauss, name="signal", n_params=2)
        bkg = ScaledModel(flat, name="bkg", n_params=0)
        total = sig + bkg

        x = np.linspace(-3, 3, 100)
        # sig: N_sig=100, mu=0, sigma=1 | bkg: N_bkg=10
        y = total(x, 100.0, 0.0, 1.0, 10.0)
        assert y.shape == (100,)
        assert np.all(y > 0)

    def test_parameter_names(self):
        from physanalysis.model import ScaledModel

        def gauss(x, mu, sigma):
            return np.ones_like(x)

        m = ScaledModel(gauss, name="peak")
        assert m.parameter_names == ["N_peak", "peak_p0", "peak_p1"]

    def test_subtract(self):
        from physanalysis.model import CompositeModel

        m1 = lambda x, a: a * np.ones_like(x)  # noqa: E731
        m2 = lambda x, b: b * np.ones_like(x)  # noqa: E731
        total = CompositeModel(m1, m2, operator="-")
        x = np.array([1.0, 2.0])
        result = total(x, 5.0, 3.0)
        np.testing.assert_allclose(result, 2.0)

    def test_invalid_operator(self):
        from physanalysis.model import CompositeModel

        with pytest.raises(ValueError):
            CompositeModel(lambda x: x, lambda x: x, operator="/")


# ---------------------------------------------------------------------------
# Efficiency
# ---------------------------------------------------------------------------

class TestEfficiency:
    def test_basic(self):
        from physanalysis import Efficiency, Histogram1D

        edges = np.linspace(0, 10, 11)
        total = Histogram1D(counts=np.full(10, 100.0), edges=edges)
        passed = Histogram1D(counts=np.full(10, 50.0), edges=edges)
        eff = Efficiency(passed, total, method="wilson")
        np.testing.assert_allclose(eff.values, 0.5)
        assert eff.n_bins == 10
        assert np.all(eff.lower < eff.values)
        assert np.all(eff.upper > eff.values)

    def test_zero_total(self):
        from physanalysis import Efficiency, Histogram1D

        edges = np.array([0.0, 1.0, 2.0])
        total = Histogram1D(counts=np.array([0.0, 10.0]), edges=edges)
        passed = Histogram1D(counts=np.array([0.0, 5.0]), edges=edges)
        eff = Efficiency(passed, total)
        assert np.isnan(eff.values[0])
        assert not np.isnan(eff.values[1])

    def test_array_input(self):
        from physanalysis import Efficiency

        passed = np.array([50.0, 80.0, 30.0])
        total = np.array([100.0, 100.0, 100.0])
        eff = Efficiency(passed, total, method="clopper-pearson")
        np.testing.assert_allclose(eff.values, [0.5, 0.8, 0.3])

    def test_passed_exceeds_total(self):
        from physanalysis import Efficiency

        with pytest.raises(ValueError, match="exceed"):
            Efficiency(np.array([110.0]), np.array([100.0]))

    def test_mismatched_edges(self):
        from physanalysis import Efficiency, Histogram1D

        h1 = Histogram1D(counts=np.array([10.0]), edges=np.array([0.0, 1.0]))
        h2 = Histogram1D(counts=np.array([10.0]), edges=np.array([0.0, 2.0]))
        with pytest.raises(ValueError, match="identical bin edges"):
            Efficiency(h1, h2)

    def test_efficiency_shortcut(self):
        from physanalysis import Histogram1D

        edges = np.linspace(0, 5, 6)
        h_total = Histogram1D(counts=np.full(5, 100.0), edges=edges)
        h_pass = Histogram1D(counts=np.full(5, 60.0), edges=edges)
        eff = h_pass.efficiency(h_total)
        np.testing.assert_allclose(eff.values, 0.6)


# ---------------------------------------------------------------------------
# Histogram1D.slice
# ---------------------------------------------------------------------------

class TestHistogram1DSlice:
    def test_basic_slice(self):
        from physanalysis import Histogram1D

        rng = np.random.default_rng(0)
        h = Histogram1D(rng.normal(0, 1, 10_000), bins=100, range=(-5, 5))
        h_sl = h.slice(-1.0, 1.0)
        assert h_sl.centers[0] >= -1.0
        assert h_sl.centers[-1] <= 1.0
        assert h_sl.n_bins < h.n_bins

    def test_no_bins_in_range(self):
        from physanalysis import Histogram1D

        h = Histogram1D(np.arange(10, dtype=float), bins=10, range=(0, 10))
        with pytest.raises(ValueError, match="No bins"):
            h.slice(20.0, 30.0)

    def test_bad_range(self):
        from physanalysis import Histogram1D

        h = Histogram1D(np.arange(10, dtype=float), bins=10, range=(0, 10))
        with pytest.raises(ValueError, match="xhi must be"):
            h.slice(5.0, 2.0)


# ---------------------------------------------------------------------------
# Histogram2D.slice_x, slice_y, rebin
# ---------------------------------------------------------------------------

class TestHistogram2DExtensions:
    def setup_method(self):
        from physanalysis import Histogram2D

        rng = np.random.default_rng(1)
        x = rng.normal(0, 1, 5000)
        y = rng.normal(0, 1, 5000)
        self.h = Histogram2D(x, y, bins=(40, 40), range=((-4, 4), (-4, 4)))

    def test_slice_x(self):
        from physanalysis import Histogram1D

        sl = self.h.slice_x(-1.0, 1.0)
        assert isinstance(sl, Histogram1D)
        assert sl.n_bins == self.h.counts.shape[1]  # all y bins kept

    def test_slice_y(self):
        from physanalysis import Histogram1D

        sl = self.h.slice_y(-1.0, 1.0)
        assert isinstance(sl, Histogram1D)
        assert sl.n_bins == self.h.counts.shape[0]  # all x bins kept

    def test_rebin(self):
        h2 = self.h.rebin(x_factor=2, y_factor=4)
        assert h2.counts.shape == (20, 10)
        np.testing.assert_allclose(h2.counts.sum(), self.h.counts.sum())

    def test_rebin_bad_factor(self):
        with pytest.raises(ValueError):
            self.h.rebin(x_factor=3)  # 40 not divisible by 3


# ---------------------------------------------------------------------------
# IO: save / load NPZ
# ---------------------------------------------------------------------------

class TestHistogramIO:
    def test_save_load_1d(self):
        from physanalysis import Histogram1D

        rng = np.random.default_rng(2)
        h = Histogram1D(rng.exponential(1, 10_000), bins=50, range=(0, 10))
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
            path = tmp.name
        try:
            h.save(path)
            h2 = Histogram1D.load(path)
            np.testing.assert_allclose(h.counts, h2.counts)
            np.testing.assert_allclose(h.edges, h2.edges)
            np.testing.assert_allclose(h.sumw2, h2.sumw2)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_save_load_2d(self):
        from physanalysis import Histogram2D

        rng = np.random.default_rng(3)
        h = Histogram2D(
            rng.normal(0, 1, 1000), rng.normal(0, 1, 1000),
            bins=(20, 20), range=((-3, 3), (-3, 3))
        )
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
            path = tmp.name
        try:
            h.save(path)
            h2 = Histogram2D.load(path)
            np.testing.assert_allclose(h.counts, h2.counts)
            np.testing.assert_allclose(h.xedges, h2.xedges)
            np.testing.assert_allclose(h.yedges, h2.yedges)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_io_module_functions(self):
        from physanalysis import Histogram1D
        from physanalysis.io import save_histogram, load_histogram

        h = Histogram1D(np.arange(100, dtype=float), bins=10, range=(0, 100))
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
            path = tmp.name
        try:
            save_histogram(h, path)
            h2 = load_histogram(path)
            np.testing.assert_allclose(h.counts, h2.counts)
        finally:
            Path(path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# UnbinnedFit
# ---------------------------------------------------------------------------

class TestUnbinnedFit:
    def test_gaussian_fit(self):
        from physanalysis import UnbinnedFit

        rng = np.random.default_rng(99)
        true_mu, true_sigma = 2.0, 0.5
        data = rng.normal(true_mu, true_sigma, 2000)

        def gauss_pdf(x, mu, sigma):
            return np.exp(-0.5 * ((x - mu) / sigma) ** 2)

        fit = UnbinnedFit(
            gauss_pdf, data, p0=[0.0, 1.0],
            xmin=data.min() - 1, xmax=data.max() + 1,
        ).run()

        assert fit.result.success
        assert abs(fit.parameters[0] - true_mu) < 0.1
        assert abs(fit.parameters[1] - true_sigma) < 0.05

    def test_report(self):
        from physanalysis import UnbinnedFit

        rng = np.random.default_rng(7)
        data = rng.uniform(0, 1, 500)
        fit = UnbinnedFit(
            lambda x, a: a * np.ones_like(x),
            data, p0=[1.0],
            xmin=0, xmax=1,
            parameter_names=["amplitude"],
        ).run()
        report = fit.report()
        assert "amplitude" in report
        assert "Unbinned ML Fit" in report

    def test_extended_fit(self):
        from physanalysis import UnbinnedFit

        rng = np.random.default_rng(55)
        n_true = 300
        data = rng.normal(0, 1, n_true)

        def gauss_pdf(x, n_exp, mu, sigma):
            return np.exp(-0.5 * ((x - mu) / sigma) ** 2)

        fit = UnbinnedFit(
            gauss_pdf, data, p0=[250.0, 0.0, 1.0],
            extended=True, xmin=-5, xmax=5,
            bounds=[(1, None), (None, None), (0.01, None)],
        ).run()

        # N_exp should be close to n_true
        assert abs(fit.parameters[0] - n_true) < 50

    def test_requires_run(self):
        from physanalysis import UnbinnedFit

        fit = UnbinnedFit(lambda x: np.ones_like(x), np.array([1.0]), p0=[1.0])
        with pytest.raises(RuntimeError, match="run()"):
            fit.report()

    def test_extended_requires_range(self):
        from physanalysis import UnbinnedFit

        with pytest.raises(ValueError, match="xmin and xmax"):
            UnbinnedFit(
                lambda x, mu: np.ones_like(x),
                np.array([1.0, 2.0]),
                p0=[0.0],
                extended=True,
            )


# ---------------------------------------------------------------------------
# FitStatistics.summary
# ---------------------------------------------------------------------------

class TestFitStatisticsSummary:
    def test_summary_keys(self):
        from physanalysis import Fit

        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        y = 2.0 * x + 1.0
        dy = np.full_like(y, 0.1)
        fit = Fit(lambda x, a, b: a * x + b, x, y, yerr=dy, p0=[1.0, 0.0]).run()
        s = fit.statistics.summary()
        assert set(s.keys()) == {"chi2", "reduced_chi2", "p_value", "ndf"}
        assert s["ndf"] == 3
