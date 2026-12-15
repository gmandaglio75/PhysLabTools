import importlib.util
import numpy as np
import pytest
from physanalysis import GenPhaseSpace


def test_npz_weighted_roundtrip(tmp_path):
    gen = GenPhaseSpace([3.0, 0, 0, 0], [0.2, 0.3, 0.5], rng=10)
    events, weights = gen.generate(100)
    filename = tmp_path / "events.npz"
    gen.save(filename, events, weights)
    loaded_events, loaded_weights, metadata = GenPhaseSpace.load(filename)
    assert np.array_equal(loaded_events, events)
    assert np.array_equal(loaded_weights, weights)
    assert np.allclose(metadata["parent"], gen.parent)
    assert np.allclose(metadata["masses"], gen.masses)
    assert metadata["weighted"] is True


def test_npz_unweighted_compressed_roundtrip(tmp_path):
    gen = GenPhaseSpace([3.0, 0, 0, 0], [0.2, 0.3, 0.5], rng=11)
    events = gen.generate_unweighted(50, max_trials=10000)
    filename = tmp_path / "events.npz"
    gen.save(filename, events, compressed=True)
    loaded_events, weights, metadata = GenPhaseSpace.load(filename)
    assert np.array_equal(loaded_events, events)
    assert weights is None
    assert metadata["weighted"] is False


@pytest.mark.skipif(importlib.util.find_spec("uproot") is None, reason="uproot optional dependency not installed")
def test_root_weighted_roundtrip(tmp_path):
    gen = GenPhaseSpace([3.0, 0, 0, 0], [0.2, 0.3, 0.5], rng=12)
    events, weights = gen.generate(100)
    filename = tmp_path / "events.root"
    gen.save(filename, events, weights, tree_name="Events")
    loaded_events, loaded_weights, metadata = GenPhaseSpace.load(filename)
    assert np.array_equal(loaded_events, events)
    assert np.array_equal(loaded_weights, weights)
    assert np.allclose(metadata["parent"], gen.parent)
    assert np.allclose(metadata["masses"], gen.masses)


@pytest.mark.skipif(importlib.util.find_spec("uproot") is None, reason="uproot optional dependency not installed")
def test_generate_to_file_weighted(tmp_path):
    import uproot
    gen = GenPhaseSpace([3.0, 0, 0, 0], [0.2, 0.3, 0.5], rng=100)
    filename = tmp_path / "batch_weighted.root"
    gen.generate_to_file(250, filename, batch_size=60)
    with uproot.open(filename) as f:
        tree = f["Events"]
        assert tree.num_entries == 250
        assert "weight" in tree.keys()
        n_events = f["Events_metadata"]["n_events"].array(library="np")[0]
        assert n_events == 250


@pytest.mark.skipif(importlib.util.find_spec("uproot") is None, reason="uproot optional dependency not installed")
def test_generate_to_file_unweighted(tmp_path):
    import uproot
    gen = GenPhaseSpace([3.0, 0, 0, 0], [0.2, 0.3, 0.5], rng=101)
    filename = tmp_path / "batch_unweighted.root"
    gen.generate_to_file(
        200, filename, batch_size=50, unweighted=True,
        max_trials_per_batch=10000,
    )
    with uproot.open(filename) as f:
        tree = f["Events"]
        assert tree.num_entries == 200
        assert "weight" not in tree.keys()


@pytest.mark.skipif(importlib.util.find_spec("uproot") is None, reason="uproot optional dependency not installed")
def test_generate_to_file_roundtrip_and_conservation(tmp_path):
    gen = GenPhaseSpace([5.0, 0.0, 0.0, 3.0], [0.2, 0.3, 0.5], rng=102)
    filename = tmp_path / "batch.root"
    gen.generate_to_file(1000, filename, batch_size=200)
    events, weights, metadata = GenPhaseSpace.load(filename)
    assert events.shape == (1000, 3, 4)
    assert weights.shape == (1000,)
    assert gen.check_conservation(events)
    assert np.allclose(metadata["parent"], gen.parent)
    assert np.allclose(metadata["masses"], gen.masses)


def test_generate_to_file_rejects_non_root(tmp_path):
    gen = GenPhaseSpace([3.0, 0, 0, 0], [0.2, 0.3, 0.5], rng=103)
    if importlib.util.find_spec("uproot") is None:
        pytest.skip("uproot optional dependency not installed")
    with pytest.raises(ValueError):
        gen.generate_to_file(100, tmp_path / "events.npz")


@pytest.mark.skipif(importlib.util.find_spec("uproot") is None, reason="uproot optional dependency not installed")
def test_generate_to_file_no_overwrite(tmp_path):
    gen = GenPhaseSpace([3.0, 0, 0, 0], [0.2, 0.3, 0.5], rng=104)
    filename = tmp_path / "events.root"
    gen.generate_to_file(10, filename, batch_size=5)
    with pytest.raises(FileExistsError):
        gen.generate_to_file(10, filename, batch_size=5, overwrite=False)


def test_npz_preserves_flow(tmp_path):
    from physanalysis import Histogram1D
    from physanalysis.io import load_histogram, save_histogram
    h = Histogram1D([-5.0, 0.5, 1.5, 9.0, 9.0], bins=2, range=(0, 2),
                    weights=[2.0, 1.0, 1.0, 0.5, 1.5])
    save_histogram(h, tmp_path / "h.npz")
    back = load_histogram(tmp_path / "h.npz")
    for name in ("underflow", "overflow", "underflow_error", "overflow_error",
                 "underflow_entries", "overflow_entries", "entries", "total_entries"):
        assert getattr(back, name) == getattr(h, name), name


def test_npz_without_flow_still_loads(tmp_path):
    from physanalysis.io import load_histogram
    np.savez(tmp_path / "old.npz", counts=[1.0, 2.0], edges=[0.0, 1.0, 2.0],
             sumw2=[1.0, 2.0], _type="Histogram1D", _entries=3)
    back = load_histogram(tmp_path / "old.npz")
    assert back.entries == 3 and back.underflow == 0.0
