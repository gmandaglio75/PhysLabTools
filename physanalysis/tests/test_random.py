import numpy as np
import pytest
from scipy.stats import kstest

from physanalysis import GetRandom


def exponential_pdf(x):
    return np.exp(-x)


def truncated_exponential_cdf(x, xmax=5.0):
    x = np.asarray(x)
    return (1.0 - np.exp(-x)) / (1.0 - np.exp(-xmax))


def test_getrandom_reproducible_seed():
    a = GetRandom(exponential_pdf, 0.0, 5.0, rng=123).sample(1000)
    b = GetRandom(exponential_pdf, 0.0, 5.0, rng=123).sample(1000)
    assert np.array_equal(a, b)


def test_getrandom_range_shape_and_call():
    generator = GetRandom(exponential_pdf, 0.0, 5.0, rng=1)
    sample = generator((20, 10))
    assert sample.shape == (20, 10)
    assert np.all((sample >= 0.0) & (sample <= 5.0))


def test_getrandom_inverse_cdf_roundtrip():
    generator = GetRandom(exponential_pdf, 0.0, 5.0)
    u = np.linspace(0.01, 0.99, 100)
    assert np.allclose(generator.cdf(generator.inverse_cdf(u)), u, atol=2e-4)


def test_getrandom_distribution_ks():
    generator = GetRandom(exponential_pdf, 0.0, 5.0, n_grid=20001, rng=42)
    sample = generator.sample(20000)
    result = kstest(sample, truncated_exponential_cdf)
    assert result.pvalue > 1e-3


@pytest.mark.parametrize("pdf", [lambda x: -np.ones_like(x), lambda x: np.zeros_like(x)])
def test_getrandom_rejects_invalid_pdf(pdf):
    with pytest.raises(ValueError):
        GetRandom(pdf, 0.0, 1.0)
