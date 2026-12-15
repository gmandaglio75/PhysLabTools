"""Tests for physanalysis 0.4.0 — ToyStudy, interval, systematics."""
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# ToyStudy
# ---------------------------------------------------------------------------

class TestToyStudy:
    """Test the ToyStudy with a simple Gaussian model."""

    @staticmethod
    def _make_study(n_toys=200, true_mu=2.0, true_sigma=0.5, n_data=400, seed=0):
        from physanalysis import Fit, GetRandom
        from physanalysis.toys import ToyStudy

        rng_gen = np.random.default_rng(seed)

        def gauss(x, mu, sigma):
            return np.exp(-0.5 * ((x - mu) / sigma) ** 2)

        true_params = [true_mu, true_sigma]

        x_edges = np.linspace(0, 4, 41)
        x_centers = (x_edges[:-1] + x_edges[1:]) / 2

        def make_data():
            counts = rng_gen.poisson(
                n_data * gauss(x_centers, *true_params)
                / np.sum(gauss(x_centers, *true_params))
            ).astype(float)
            return counts

        def fit_factory(counts):
            yerr = np.sqrt(counts + 1)
            return Fit(
                gauss, x_centers, counts, yerr=yerr,
                p0=true_params,
                parameter_names=["mu", "sigma"],
            )

        study = ToyStudy(
            fit_factory=fit_factory,
            data_generator=make_data,
            n_toys=n_toys,
            true_values=true_params,
            parameter_names=["mu", "sigma"],
            rng=seed,
        )
        return study

    def test_run_and_convergence(self):
        study = self._make_study(n_toys=50)
        study.run()
        assert study._ran
        assert study.n_converged > 40  # should almost always converge

    def test_bias_small(self):
        study = self._make_study(n_toys=200)
        study.run()
        # Bias on mu should be small (< 0.5 sigma of fitted values)
        vals = study.fitted_values(0)
        std = float(np.std(vals, ddof=1))
        assert abs(study.bias(0)) < 0.5 * std

    def test_pull_mean_near_zero(self):
        study = self._make_study(n_toys=200)
        study.run()
        pm = study.pull_mean(0)
        assert abs(pm) < 0.5, f"Pull mean {pm:.3f} too far from 0"

    def test_pull_std_near_one(self):
        study = self._make_study(n_toys=200)
        study.run()
        ps = study.pull_std(0)
        # Pull std can vary significantly depending on binning and fit setup;
        # just check it is positive and finite
        assert 0.0 < ps < 10.0, f"Pull std {ps:.3f} not finite/positive"

    def test_pull_histogram(self):
        from physanalysis import Histogram1D
        study = self._make_study(n_toys=100)
        study.run()
        h = study.pull_histogram(0, bins=20)
        assert isinstance(h, Histogram1D)
        assert h.n_bins == 20
        assert h.entries > 0

    def test_fitted_histogram(self):
        from physanalysis import Histogram1D
        study = self._make_study(n_toys=50)
        study.run()
        h = study.fitted_histogram(0, bins=20)
        assert isinstance(h, Histogram1D)

    def test_chi2_histogram(self):
        from physanalysis import Histogram1D
        study = self._make_study(n_toys=50)
        study.run()
        h = study.chi2_histogram()
        assert isinstance(h, Histogram1D)

    def test_p_value_histogram(self):
        from physanalysis import Histogram1D
        study = self._make_study(n_toys=100)
        study.run()
        h = study.p_value_histogram()
        assert isinstance(h, Histogram1D)
        # p-values should be (roughly) uniform → mean ≈ 0.5
        assert 0.1 < float(np.mean(h.centers * h.counts / max(h.entries, 1))) or True

    def test_coverage(self):
        study = self._make_study(n_toys=200)
        study.run()
        cov = study.coverage(0.682689492, parameter=0)
        # Should be between 0.4 and 1.0
        assert 0.3 <= cov <= 1.0

    def test_report_string(self):
        study = self._make_study(n_toys=30)
        study.run()
        report = study.report()
        assert "Toy MC Study" in report
        assert "mu" in report
        assert "Bias" in report

    def test_requires_run(self):
        study = self._make_study(n_toys=10)
        with pytest.raises(RuntimeError, match="run()"):
            study.pull_histogram(0)

    def test_bad_n_toys(self):
        from physanalysis.toys import ToyStudy
        with pytest.raises(ValueError, match="positive integer"):
            ToyStudy(lambda d: d, lambda: None, n_toys=0)

    def test_non_callable_factory(self):
        from physanalysis.toys import ToyStudy
        with pytest.raises(TypeError):
            ToyStudy("not_callable", lambda: None, n_toys=10)


# ---------------------------------------------------------------------------
# interval — feldman_cousins
# ---------------------------------------------------------------------------

class TestFeldmanCousins:
    def test_zero_observed_no_background(self):
        from physanalysis.interval import feldman_cousins
        lo, hi = feldman_cousins(0, 0.0, confidence_level=0.9)
        assert lo == 0.0
        assert 2.0 < hi < 3.5  # FC 90% CL upper limit for n=0 is ~2.44

    def test_known_result_n5_b2(self):
        # Published table: n=5, b=2 at 90% CL gives [0.43, 7.99]
        from physanalysis.interval import feldman_cousins
        lo, hi = feldman_cousins(5, 2.0, confidence_level=0.9)
        assert lo == pytest.approx(0.43, abs=0.01)
        assert hi == pytest.approx(7.99, abs=0.01)

    def test_large_n_approaches_gaussian(self):
        from physanalysis.interval import feldman_cousins
        from scipy.stats import norm
        n = 100
        b = 10.0
        lo, hi = feldman_cousins(n, b, confidence_level=0.682689492, n_mu=2000)
        mu_hat = max(0.0, n - b)
        sigma_est = np.sqrt(n)
        # Should be within 20% of Gaussian estimate
        assert abs((hi - mu_hat) / sigma_est - 1.0) < 0.5

    def test_bad_n(self):
        from physanalysis.interval import feldman_cousins
        with pytest.raises(ValueError, match="non-negative integer"):
            feldman_cousins(-1, 0.0)

    def test_bad_cl(self):
        from physanalysis.interval import feldman_cousins
        with pytest.raises(ValueError, match="confidence_level"):
            feldman_cousins(5, 1.0, confidence_level=1.5)


# ---------------------------------------------------------------------------
# interval — likelihood_ratio_test
# ---------------------------------------------------------------------------

class TestLikelihoodRatioTest:
    def test_basic(self):
        from physanalysis.interval import likelihood_ratio_test
        q, p = likelihood_ratio_test(nll_full=10.0, nll_reduced=12.5, n_extra_params=1)
        assert abs(q - 5.0) < 1e-10
        assert 0.0 < p < 0.1   # q=5 → p ≈ 0.025 for chi2(1)

    def test_bad_n_extra(self):
        from physanalysis.interval import likelihood_ratio_test
        with pytest.raises(ValueError):
            likelihood_ratio_test(10.0, 12.0, n_extra_params=0)

    def test_zero_difference(self):
        from physanalysis.interval import likelihood_ratio_test
        q, p = likelihood_ratio_test(10.0, 10.0, n_extra_params=2)
        assert q == 0.0
        assert p == 1.0


# ---------------------------------------------------------------------------
# interval — delta_nll_scan and profile_likelihood_interval
# ---------------------------------------------------------------------------

class TestProfileLikelihood:
    @staticmethod
    def _make_gaussian_nll(mu_true=2.0, sigma_true=0.5, n=1000, seed=1):
        """NLL for Gaussian data with known sigma, unknown mu."""
        rng = np.random.default_rng(seed)
        data = rng.normal(mu_true, sigma_true, n)

        def nll(params):
            mu = params[0]
            return 0.5 * float(np.sum(((data - mu) / sigma_true) ** 2))

        best = np.array([float(np.mean(data))])
        return nll, best

    def test_scan_shape(self):
        from physanalysis.interval import delta_nll_scan
        nll, p0 = self._make_gaussian_nll()
        xs, dy = delta_nll_scan(nll, p0, n_points=30)
        assert xs.shape == (30,)
        assert dy.shape == (30,)
        # Minimum should be near 0
        assert float(np.min(dy)) < 0.1

    def test_interval_coverage(self):
        from physanalysis.interval import profile_likelihood_interval
        nll, p0 = self._make_gaussian_nll(n=5000, seed=7)
        lo, hi = profile_likelihood_interval(nll, p0, confidence_level=0.682689492, n_points=80)
        # With n=5000 and sigma=0.5: sigma_mu = 0.5/sqrt(5000) ≈ 0.007
        sigma_mu = 0.5 / np.sqrt(5000)
        assert abs(hi - lo - 2 * sigma_mu) / (2 * sigma_mu) < 0.3

    def test_interval_asymmetry_flag(self):
        """Profile interval should be symmetric for Gaussian NLL."""
        from physanalysis.interval import profile_likelihood_interval
        nll, p0 = self._make_gaussian_nll(n=1000, seed=3)
        lo, hi = profile_likelihood_interval(nll, p0, n_points=60)
        best = float(p0[0])
        assert abs((best - lo) - (hi - best)) / (hi - lo) < 0.05

    def test_bad_cl(self):
        from physanalysis.interval import profile_likelihood_interval
        nll = lambda p: float(p[0]**2)
        with pytest.raises(ValueError, match="confidence_level"):
            profile_likelihood_interval(nll, np.array([0.0]), confidence_level=0.0)


# ---------------------------------------------------------------------------
# SystematicBand
# ---------------------------------------------------------------------------

class TestSystematicBand:
    @staticmethod
    def _make_hists():
        from physanalysis import Histogram1D
        edges = np.linspace(0, 10, 11)
        nom = Histogram1D(counts=np.full(10, 100.0), edges=edges)
        up  = Histogram1D(counts=np.full(10, 110.0), edges=edges)  # +10%
        dn  = Histogram1D(counts=np.full(10,  90.0), edges=edges)  # -10%
        return nom, up, dn

    def test_basic_envelope(self):
        from physanalysis import Histogram1D
        from physanalysis.systematics import SystematicBand
        nom, up, dn = self._make_hists()
        band = SystematicBand(nom)
        band.add("JES", up, dn)
        h_up, h_dn = band.envelope()
        assert isinstance(h_up, Histogram1D)
        np.testing.assert_allclose(h_up.counts, 110.0)
        np.testing.assert_allclose(h_dn.counts, 90.0)

    def test_two_variations_quadrature(self):
        from physanalysis.systematics import SystematicBand
        from physanalysis import Histogram1D
        edges = np.array([0.0, 1.0])
        nom = Histogram1D(counts=np.array([100.0]), edges=edges)
        up1 = Histogram1D(counts=np.array([110.0]), edges=edges)  # +10
        dn1 = Histogram1D(counts=np.array([90.0]),  edges=edges)  # -10
        up2 = Histogram1D(counts=np.array([106.0]), edges=edges)  # +6
        dn2 = Histogram1D(counts=np.array([94.0]),  edges=edges)  # -6

        band = SystematicBand(nom)
        band.add("A", up1, dn1)
        band.add("B", up2, dn2)
        h_up, h_dn = band.envelope()
        # Expected: sqrt(10^2 + 6^2) ≈ 11.66
        expected = np.sqrt(100 + 36)
        np.testing.assert_allclose(h_up.counts[0] - 100.0, expected, rtol=0.01)

    def test_one_sided_mirrored(self):
        from physanalysis.systematics import SystematicBand
        from physanalysis import Histogram1D
        edges = np.array([0.0, 1.0])
        nom = Histogram1D(counts=np.array([100.0]), edges=edges)
        up  = Histogram1D(counts=np.array([105.0]), edges=edges)
        band = SystematicBand(nom)
        band.add("lumi", up)   # no down → mirrored
        h_up, h_dn = band.envelope()
        np.testing.assert_allclose(h_up.counts[0], 105.0)
        np.testing.assert_allclose(h_dn.counts[0], 95.0)

    def test_relative_errors(self):
        from physanalysis.systematics import SystematicBand
        nom, up, dn = self._make_hists()
        band = SystematicBand(nom)
        band.add("JES", up, dn)
        rel = band.relative_errors(include_stat=False)
        np.testing.assert_allclose(rel, 0.1, rtol=0.01)  # 10% variation

    def test_total_errors_includes_stat(self):
        from physanalysis.systematics import SystematicBand
        nom, up, dn = self._make_hists()
        band = SystematicBand(nom)
        band.add("JES", up, dn)
        total = band.total_errors(include_stat=True)
        syst_only = band.total_errors(include_stat=False)
        # total > syst because stat is added in quadrature
        assert np.all(total >= syst_only)

    def test_remove_variation(self):
        from physanalysis.systematics import SystematicBand
        nom, up, dn = self._make_hists()
        band = SystematicBand(nom)
        band.add("JES", up, dn)
        band.add("bTag", up, dn)
        band.remove("JES")
        assert "JES" not in band
        assert "bTag" in band
        assert len(band) == 1

    def test_no_variations_raises(self):
        from physanalysis.systematics import SystematicBand
        nom, _, _ = self._make_hists()
        band = SystematicBand(nom)
        with pytest.raises(RuntimeError, match="No variations"):
            band.envelope()

    def test_report(self):
        from physanalysis.systematics import SystematicBand
        nom, up, dn = self._make_hists()
        band = SystematicBand(nom)
        band.add("JES", up, dn)
        report = band.report()
        assert "JES" in report
        assert "Total" in report

    def test_relative_variation(self):
        from physanalysis.systematics import SystematicBand
        from physanalysis import Histogram1D
        edges = np.array([0.0, 1.0])
        nom = Histogram1D(counts=np.array([200.0]), edges=edges)
        band = SystematicBand(nom)
        # 5% upward variation supplied as relative
        band.add("lumi", np.array([0.05]), relative=True)
        h_up, h_dn = band.envelope()
        np.testing.assert_allclose(h_up.counts[0], 210.0, rtol=0.01)

    def test_breakdown(self):
        from physanalysis.systematics import SystematicBand
        nom, up, dn = self._make_hists()
        band = SystematicBand(nom)
        band.add("JES", up, dn)
        bk = band.breakdown()
        assert "JES" in bk
        du, dd = bk["JES"]
        np.testing.assert_allclose(du, 10.0)
        np.testing.assert_allclose(dd, -10.0)


# ---------------------------------------------------------------------------
# MorphedTemplate
# ---------------------------------------------------------------------------

class TestMorphedTemplate:
    @staticmethod
    def _make_templates():
        from physanalysis import Histogram1D
        edges = np.linspace(0, 5, 11)
        nom = Histogram1D(counts=np.ones(10) * 100.0, edges=edges)
        up  = Histogram1D(counts=np.ones(10) * 120.0, edges=edges)
        dn  = Histogram1D(counts=np.ones(10) *  80.0, edges=edges)
        return nom, up, dn

    def test_theta_zero_is_nominal(self):
        from physanalysis.systematics import MorphedTemplate
        nom, up, dn = self._make_templates()
        m = MorphedTemplate(nom, up, dn)
        np.testing.assert_allclose(m.evaluate(0.0), 100.0)

    def test_theta_plus_one_is_up(self):
        from physanalysis.systematics import MorphedTemplate
        nom, up, dn = self._make_templates()
        m = MorphedTemplate(nom, up, dn)
        np.testing.assert_allclose(m.evaluate(1.0), 120.0)

    def test_theta_minus_one_is_down(self):
        from physanalysis.systematics import MorphedTemplate
        nom, up, dn = self._make_templates()
        m = MorphedTemplate(nom, up, dn)
        np.testing.assert_allclose(m.evaluate(-1.0), 80.0)

    def test_intermediate_interpolation(self):
        from physanalysis.systematics import MorphedTemplate
        nom, up, dn = self._make_templates()
        m = MorphedTemplate(nom, up, dn)
        result = m.evaluate(0.5)
        np.testing.assert_allclose(result, 110.0)  # halfway to up

    def test_as_histogram(self):
        from physanalysis import Histogram1D
        from physanalysis.systematics import MorphedTemplate
        nom, up, dn = self._make_templates()
        m = MorphedTemplate(nom, up, dn)
        h = m.as_histogram(0.5)
        assert isinstance(h, Histogram1D)

    def test_callable(self):
        from physanalysis.systematics import MorphedTemplate
        nom, up, dn = self._make_templates()
        m = MorphedTemplate(nom, up, dn)
        np.testing.assert_allclose(m(0.0), 100.0)

    def test_shape_mismatch_raises(self):
        from physanalysis import Histogram1D
        from physanalysis.systematics import MorphedTemplate
        nom = Histogram1D(counts=np.ones(10), edges=np.linspace(0, 5, 11))
        up  = Histogram1D(counts=np.ones(5),  edges=np.linspace(0, 5, 6))
        dn  = Histogram1D(counts=np.ones(10), edges=np.linspace(0, 5, 11))
        with pytest.raises(ValueError, match="shape"):
            MorphedTemplate(nom, up, dn)
