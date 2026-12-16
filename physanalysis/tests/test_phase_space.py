import numpy as np
import pytest

from physanalysis import GenPhaseSpace, mass


def test_two_body_decay_conservation_mass_shell_and_weight():
    gen = GenPhaseSpace([5.0, 0, 0, 0], [1.0, 1.5], rng=1)
    events, weights = gen.generate(1000)
    assert events.shape == (1000, 2, 4)
    assert np.allclose(np.sum(events, axis=1), [5, 0, 0, 0], atol=2e-12)
    assert np.allclose(mass(events), [1.0, 1.5], atol=2e-12)
    assert np.allclose(weights, 1.0)


def test_nbody_boosted_parent_conservation():
    parent = [5.0, 0.0, 0.0, 3.0]  # invariant mass 4
    gen = GenPhaseSpace(parent, [0.2, 0.3, 0.5], rng=2)
    events, weights = gen.generate(2000)
    assert gen.check_conservation(events)
    assert np.all(weights >= 0)
    assert np.all(weights <= 1 + 1e-12)


def test_unweighted_generation_returns_requested_number():
    gen = GenPhaseSpace([3.0, 0, 0, 0], [0.2, 0.3, 0.5], rng=3)
    events, trials = gen.generate_unweighted(200, return_trials=True, max_trials=10000)
    assert events.shape == (200, 3, 4)
    assert trials >= 200
    assert gen.check_conservation(events)


def test_matrix_element_weighting():
    gen = GenPhaseSpace([3.0, 0, 0, 0], [0.2, 0.3, 0.5], rng=4)
    _, base = gen.generate(100)
    gen = GenPhaseSpace([3.0, 0, 0, 0], [0.2, 0.3, 0.5], rng=4)
    _, weighted = gen.generate_weighted(100, matrix_element=lambda event: 2.0)
    assert np.allclose(weighted, 2 * base)


def test_unweighted_matrix_element_bound_is_enforced():
    gen = GenPhaseSpace([3.0, 0, 0, 0], [0.2, 0.3, 0.5], rng=5)
    with pytest.raises(RuntimeError):
        gen.generate_unweighted(
            1, matrix_element=lambda event: 2.0, matrix_element_max=1.0, max_trials=100
        )


def test_forbidden_decay_rejected():
    with pytest.raises(ValueError):
        GenPhaseSpace([1.0, 0, 0, 0], [0.7, 0.7])


# ============================================================
# Events integration
# ============================================================


def test_generate_events_returns_events():
    """generate_events() returns an Events object."""

    from physanalysis import Events

    parent = np.array(
        [5.0, 0.0, 0.0, 0.0]
    )

    gen = GenPhaseSpace(
        parent,
        [1.0, 1.0],
        rng=12345,
    )

    events = gen.generate_events(10)

    assert isinstance(events, Events)


def test_generate_events_number_of_events():

    parent = np.array(
        [5.0, 0.0, 0.0, 0.0]
    )

    gen = GenPhaseSpace(
        parent,
        [1.0, 1.0],
        rng=12345,
    )

    events = gen.generate_events(25)

    assert events.n_events == 25


def test_generate_events_branches():

    parent = np.array(
        [5.0, 0.0, 0.0, 0.0]
    )

    gen = GenPhaseSpace(
        parent,
        [1.0, 1.0],
        rng=12345,
    )

    events = gen.generate_events(10)

    assert set(events.branches) == {
        "p",
        "weight",
    }


def test_generate_events_shapes():

    parent = np.array(
        [5.0, 0.0, 0.0, 0.0]
    )

    gen = GenPhaseSpace(
        parent,
        [1.0, 1.0],
        rng=12345,
    )

    events = gen.generate_events(20)

    assert events["p"].shape == (
        20,
        2,
        4,
    )

    assert events["weight"].shape == (
        20,
    )


def test_generate_events_metadata():

    parent = np.array(
        [5.0, 0.0, 0.0, 0.0]
    )

    gen = GenPhaseSpace(
        parent,
        [1.0, 1.0],
        rng=12345,
    )

    events = gen.generate_events(10)

    assert (
        events.metadata["generator"]
        == "GenPhaseSpace"
    )

    assert (
        events.metadata["n_particles"]
        == 2
    )


def test_generate_events_conservation():

    parent = np.array(
        [5.0, 0.0, 0.0, 0.0]
    )

    gen = GenPhaseSpace(
        parent,
        [1.0, 1.0],
        rng=12345,
    )

    events = gen.generate_events(100)

    total = np.sum(
        events["p"],
        axis=1,
    )

    expected = np.broadcast_to(
        parent,
        total.shape,
    )

    np.testing.assert_allclose(
        total,
        expected,
        rtol=1e-10,
        atol=1e-10,
    )


def test_generate_events_masses():

    parent = np.array(
        [5.0, 0.0, 0.0, 0.0]
    )

    masses = np.array(
        [1.0, 1.5]
    )

    gen = GenPhaseSpace(
        parent,
        masses,
        rng=12345,
    )

    events = gen.generate_events(100)

    momenta = events["p"]

    for i, expected_mass in enumerate(masses):

        calculated_mass = mass(
            momenta[:, i]
        )

        np.testing.assert_allclose(
            calculated_mass,
            expected_mass,
            rtol=1e-10,
            atol=1e-10,
        )


def test_generate_events_weights_finite():

    parent = np.array(
        [5.0, 0.0, 0.0, 0.0]
    )

    gen = GenPhaseSpace(
        parent,
        [1.0, 1.0],
        rng=12345,
    )

    events = gen.generate_events(100)

    assert np.all(
        np.isfinite(
            events["weight"]
        )
    )

    assert np.all(
        events["weight"] >= 0
    )


@pytest.mark.parametrize("pz", [0.0, 3.0, 1000.0])
def test_massless_particles_conserve_momentum(pz):
    muon = 0.1056584
    parent = np.array([np.hypot(muon, pz), 0, 0, pz])
    gen = GenPhaseSpace(parent, [0, 0, 0], rng=1)
    events, _ = gen.generate(20_000)
    assert np.abs(events.sum(axis=1) - parent).max() < 1e-13 * parent[0]
    assert gen.check_conservation(events)


def test_check_conservation_finds_wrong_events():
    gen = GenPhaseSpace([3.0, 0, 0, 0], [0.0, 0.14, 0.5], rng=1)
    events, _ = gen.generate(10)
    broken = events.copy()
    broken[3, 0, 1] += 1e-6  # momentum not conserved
    assert not gen.check_conservation(broken)
    off_shell = events.copy()  # same total, wrong masses
    off_shell[3, 0, 0] += 1e-6
    off_shell[3, 1, 0] -= 1e-6
    assert not gen.check_conservation(off_shell)
