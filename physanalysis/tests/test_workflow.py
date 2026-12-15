import numpy as np
import pytest

from physanalysis import (
    Events,
    GenPhaseSpace,
    Histogram1D,
    Histogram2D,
    invariant_mass,
    mass,
)


def _three_body_generator(seed=12345):
    """Return a reproducible three-body phase-space generator."""
    return GenPhaseSpace(
        [5.0, 0.0, 0.0, 0.0],
        [0.5, 0.7, 0.9],
        rng=seed,
    )


def test_phase_space_to_events_workflow():
    """GenPhaseSpace -> Events preserves the expected event structure."""
    gen = _three_body_generator()
    events = gen.generate_events(200)

    assert isinstance(events, Events)
    assert events.n_events == 200
    assert events["p"].shape == (200, 3, 4)
    assert events["weight"].shape == (200,)
    assert np.all(np.isfinite(events["p"]))
    assert np.all(np.isfinite(events["weight"]))


def test_generated_events_satisfy_four_momentum_conservation():
    """The integrated workflow preserves total four-momentum event by event."""
    gen = _three_body_generator(seed=100)
    events = gen.generate_events(300)

    total = np.sum(events["p"], axis=1)
    expected = np.broadcast_to(gen.parent, total.shape)

    np.testing.assert_allclose(total, expected, rtol=1e-10, atol=1e-10)
    assert gen.check_conservation(events["p"])


def test_generated_particle_masses_survive_events_container():
    """Generated daughter four-vectors retain their requested masses."""
    gen = _three_body_generator(seed=101)
    events = gen.generate_events(250)

    for i, expected_mass in enumerate(gen.masses):
        np.testing.assert_allclose(
            mass(events["p"][:, i]),
            expected_mass,
            rtol=1e-10,
            atol=1e-10,
        )


def test_events_to_weighted_histogram1d_workflow():
    """Events -> invariant mass -> weighted Histogram1D works end to end."""
    gen = _three_body_generator(seed=102)
    events = gen.generate_events(500)

    p = events["p"]
    m12 = invariant_mass(p[:, 0], p[:, 1])

    hist = Histogram1D(
        m12,
        bins=30,
        weights=events["weight"],
    )

    assert hist.entries == 500
    assert hist.sumw == pytest.approx(np.sum(events["weight"]))
    assert hist.sumw2_total == pytest.approx(
        np.sum(events["weight"] ** 2)
    )
    assert np.all(hist.sumw2 >= 0.0)
    assert np.all(hist.errors >= 0.0)


def test_events_filter_to_histogram_workflow():
    """Events.filter() remains consistent with downstream histogramming."""
    gen = _three_body_generator(seed=103)
    events = gen.generate_events(400)

    p = events["p"]
    m12 = invariant_mass(p[:, 0], p[:, 1])
    cut = m12 > np.median(m12)

    selected = events.filter(cut)
    selected_m12 = invariant_mass(
        selected["p"][:, 0],
        selected["p"][:, 1],
    )

    hist = Histogram1D(
        selected_m12,
        bins=20,
        weights=selected["weight"],
    )

    assert selected.n_events == np.count_nonzero(cut)
    assert hist.entries == selected.n_events
    assert hist.sumw == pytest.approx(np.sum(selected["weight"]))


def test_three_body_to_histogram2d_workflow():
    """Three-body phase space can be mapped to a weighted Dalitz-like plot."""
    gen = _three_body_generator(seed=104)
    events = gen.generate_events(600)

    p = events["p"]
    m12_sq = invariant_mass(p[:, 0], p[:, 1]) ** 2
    m23_sq = invariant_mass(p[:, 1], p[:, 2]) ** 2

    hist2d = Histogram2D(
        m12_sq,
        m23_sq,
        bins=(25, 25),
        weights=events["weight"],
    )

    assert hist2d.entries == 600
    assert hist2d.shape == (25, 25)
    assert hist2d.sumw == pytest.approx(np.sum(events["weight"]))
    assert hist2d.sumw2_total == pytest.approx(
        np.sum(events["weight"] ** 2)
    )


def test_histogram2d_projection_workflow():
    """A Histogram2D projection returns a consistent Histogram1D."""
    gen = _three_body_generator(seed=105)
    events = gen.generate_events(450)

    p = events["p"]
    m12_sq = invariant_mass(p[:, 0], p[:, 1]) ** 2
    m23_sq = invariant_mass(p[:, 1], p[:, 2]) ** 2

    hist2d = Histogram2D(
        m12_sq,
        m23_sq,
        bins=(18, 16),
        weights=events["weight"],
    )

    hx = hist2d.project_x()
    hy = hist2d.project_y()

    assert isinstance(hx, Histogram1D)
    assert isinstance(hy, Histogram1D)

    np.testing.assert_allclose(hx.counts, np.sum(hist2d.counts, axis=1))
    np.testing.assert_allclose(hy.counts, np.sum(hist2d.counts, axis=0))
    np.testing.assert_allclose(hx.sumw2, np.sum(hist2d.sumw2, axis=1))
    np.testing.assert_allclose(hy.sumw2, np.sum(hist2d.sumw2, axis=0))

    assert hx.sumw == pytest.approx(hist2d.sumw)
    assert hy.sumw == pytest.approx(hist2d.sumw)
    assert hx.sumw2_total == pytest.approx(hist2d.sumw2_total)
    assert hy.sumw2_total == pytest.approx(hist2d.sumw2_total)
