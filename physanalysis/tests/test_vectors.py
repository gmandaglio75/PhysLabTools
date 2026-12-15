import numpy as np
import pytest

from physanalysis import (
    LorentzVector, beta, boost, boost_to_rest, delta_phi, delta_r,
    eta, invariant_mass, mass, mass2, minkowski_dot, momentum, pt,
)


def test_mass_and_minkowski_dot():
    p = np.array([5.0, 3.0, 0.0, 0.0])
    assert mass(p) == pytest.approx(4.0)
    assert mass2(p) == pytest.approx(16.0)
    assert minkowski_dot(p, p) == pytest.approx(16.0)
    assert momentum(p) == pytest.approx(3.0)


def test_boost_preserves_mass_and_inverse_rest_boost():
    p = np.array([5.0, 0.0, 0.0, 0.0])
    moving = boost(p, [0.3, -0.2, 0.1])
    assert mass(moving) == pytest.approx(5.0, abs=1e-12)
    assert np.allclose(boost_to_rest(moving, moving), p, atol=1e-12)


def test_vectorized_kinematics():
    vectors = np.array([[5.0, 3.0, 0.0, 0.0], [5.0, 0.0, 4.0, 0.0]])
    assert np.allclose(pt(vectors), [3.0, 4.0])
    assert eta(vectors).shape == (2,)


def test_invariant_mass_of_pair():
    p1 = np.array([2.0, 1.0, 0.0, 0.0])
    p2 = np.array([2.0, -1.0, 0.0, 0.0])
    assert invariant_mass(p1, p2) == pytest.approx(4.0)


def test_delta_phi_wrapping_and_delta_r():
    p1 = np.array([2.0, -1.0, 0.01, 0.2])
    p2 = np.array([2.0, -1.0, -0.01, 0.2])
    assert abs(delta_phi(p1, p2)) < 0.1
    assert delta_r(p1, p2) >= 0


def test_lorentz_vector_arithmetic():
    p1 = LorentzVector(2, 1, 0, 0)
    p2 = LorentzVector(2, -1, 0, 0)
    total = p1 + p2
    assert total.mass == pytest.approx(4.0)
    assert np.allclose(np.asarray(total), [4, 0, 0, 0])
    assert np.allclose(p1.beta, beta(np.asarray(p1)))
