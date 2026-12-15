"""TTree and RNTuple event files."""
import numpy as np
import pytest

from physanalysis import Events, GenPhaseSpace
from physanalysis._root import can_write_rntuple

uproot = pytest.importorskip("uproot")
CLASSNAMES = {"ttree": "TTree", "rntuple": "ROOT::RNTuple"}


@pytest.fixture(params=["ttree", "rntuple"])
def fmt(request):
    if request.param == "rntuple" and not can_write_rntuple():
        pytest.skip("this uproot cannot write RNTuple")
    return request.param


def classname(path, name):
    with uproot.open(path) as f:
        return f.classname_of(name)


def test_events_roundtrip(tmp_path, fmt):
    data = {
        "energy": np.arange(5.0), "id": np.arange(5, dtype=np.int32),
        "good": np.array([True, False, True, True, False]),
        "p4": np.arange(20.0).reshape(5, 4), "all": np.arange(60.0).reshape(5, 3, 4),
    }
    path = tmp_path / "e.root"
    Events(data, metadata={"run": 7, "note": "π → μν"}).save_root(path, format=fmt)
    assert classname(path, "events") == CLASSNAMES[fmt]
    back = Events.load_root(path)
    assert back.metadata == {"run": 7, "note": "π → μν"}
    for name, values in data.items():
        np.testing.assert_array_equal(back[name], values)
        assert back[name].dtype == values.dtype


def test_default_is_ttree(tmp_path):
    Events({"x": np.arange(3.0)}).save_root(tmp_path / "e.root")
    assert classname(tmp_path / "e.root", "events") == "TTree"


def test_phase_space_files(tmp_path, fmt):
    gen = GenPhaseSpace([5.0, 0, 0, 3.0], [0.2, 0.3, 0.5], rng=1)
    events, weights = gen.generate(50)
    gen.save(tmp_path / "s.root", events, weights, format=fmt)
    loaded, loaded_weights, _ = GenPhaseSpace.load(tmp_path / "s.root")
    np.testing.assert_array_equal(loaded, events)
    np.testing.assert_array_equal(loaded_weights, weights)

    gen.generate_to_file(250, tmp_path / "b.root", batch_size=60, format=fmt)
    assert classname(tmp_path / "b.root", "Events") == CLASSNAMES[fmt]
    loaded, loaded_weights, metadata = GenPhaseSpace.load(tmp_path / "b.root")
    assert loaded.shape == (250, 3, 4) and loaded_weights.shape == (250,)
    assert gen.check_conservation(loaded)
    np.testing.assert_allclose(metadata["masses"], gen.masses)


def test_unknown_format(tmp_path):
    with pytest.raises(ValueError, match="ttree"):
        Events({"x": np.arange(3.0)}).save_root(tmp_path / "e.root", format="csv")
