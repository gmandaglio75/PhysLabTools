"""
Tests for physanalysis.events.

The test suite covers:

- Events construction
- branch validation
- dictionary-like interface
- selection and copying
- metadata
- NPZ I/O
- ROOT I/O
- complete round-trip consistency
"""

import numpy as np
import pytest

from physanalysis.events import Events


# ============================================================
# Fixtures / helpers
# ============================================================


@pytest.fixture
def sample_events():
    """A small representative Events object."""

    return Events(
        {
            "energy": np.array(
                [1.0, 2.0, 3.0, 4.0],
                dtype=np.float64,
            ),
            "particle_id": np.array(
                [11, 13, 211, 2212],
                dtype=np.int32,
            ),
            "p4": np.array(
                [
                    [1.0, 0.1, 0.2, 0.3],
                    [2.0, 0.4, 0.5, 0.6],
                    [3.0, 0.7, 0.8, 0.9],
                    [4.0, 1.0, 1.1, 1.2],
                ],
                dtype=np.float64,
            ),
        },
        metadata={
            "generator": "test",
            "sqrt_s": 3.0,
            "description": "Events test sample",
        },
    )


def assert_events_equal(original, loaded):
    """
    Check that two Events objects are equivalent.

    Branch order is deliberately ignored because storage
    backends such as ROOT do not necessarily preserve the
    insertion order of branches.
    """

    assert loaded.n_events == original.n_events

    # Same branches, independently of their order.
    assert set(loaded.branches) == set(original.branches)

    # Metadata must be preserved exactly.
    assert loaded.metadata == original.metadata

    # Data, shape and dtype must be preserved branch by branch.
    for name in original.branches:

        np.testing.assert_array_equal(
            loaded[name],
            original[name],
        )

        assert loaded[name].shape == original[name].shape
        assert loaded[name].dtype == original[name].dtype



# ============================================================
# Construction
# ============================================================


def test_empty_events():
    """Empty Events objects have zero events."""

    events = Events()

    assert len(events) == 0
    assert events.n_events == 0
    assert events.branches == ()
    assert events.metadata == {}


def test_create_from_mapping():
    """Events can be created from a mapping."""

    events = Events(
        {
            "x": np.array([1.0, 2.0, 3.0]),
            "y": np.array([4.0, 5.0, 6.0]),
        }
    )

    assert events.n_events == 3

    assert events.branches == (
        "x",
        "y",
    )


def test_invalid_data_type():
    """Initial data must be a mapping."""

    with pytest.raises(TypeError):

        Events(
            [1, 2, 3]
        )


def test_metadata():
    """Metadata are preserved by the constructor."""

    metadata = {
        "generator": "phase_space",
        "sqrt_s": 3.0,
    }

    events = Events(
        {
            "x": np.array(
                [1.0, 2.0]
            )
        },
        metadata=metadata,
    )

    assert events.metadata == metadata


# ============================================================
# Branch validation
# ============================================================


def test_empty_branch_name():
    """Empty branch names are rejected."""

    events = Events()

    with pytest.raises(ValueError):

        events.add(
            "",
            np.array([1.0, 2.0]),
        )


def test_non_string_branch_name():
    """Branch names must be strings."""

    events = Events()

    with pytest.raises(ValueError):

        events.add(
            123,
            np.array([1.0, 2.0]),
        )


def test_scalar_branch_rejected():
    """Branches must have an event dimension."""

    events = Events()

    with pytest.raises(ValueError):

        events.add(
            "x",
            42.0,
        )


def test_inconsistent_number_of_events():
    """All branches must have the same number of events."""

    events = Events(
        {
            "x": np.array(
                [1.0, 2.0, 3.0]
            )
        }
    )

    with pytest.raises(ValueError):

        events.add(
            "y",
            np.array(
                [1.0, 2.0]
            ),
        )


# ============================================================
# add / remove
# ============================================================


def test_add_branch():
    """A branch can be added."""

    events = Events()

    events.add(
        "x",
        [1.0, 2.0, 3.0],
    )

    assert "x" in events
    assert events.n_events == 3


def test_add_returns_self():
    """add() supports method chaining."""

    events = Events()

    result = events.add(
        "x",
        [1.0, 2.0],
    )

    assert result is events


def test_add_copy():
    """copy=True makes an independent branch copy."""

    x = np.array(
        [1.0, 2.0, 3.0]
    )

    events = Events()

    events.add(
        "x",
        x,
        copy=True,
    )

    x[0] = 999.0

    assert events["x"][0] == 1.0


def test_replace_branch():
    """Existing branches can be replaced."""

    events = Events(
        {
            "x": np.array(
                [1.0, 2.0]
            )
        }
    )

    events["x"] = np.array(
        [10.0, 20.0]
    )

    np.testing.assert_array_equal(
        events["x"],
        [10.0, 20.0],
    )


def test_remove_branch():
    """remove() returns the removed array."""

    events = Events(
        {
            "x": np.array(
                [1.0, 2.0]
            )
        }
    )

    removed = events.remove("x")

    np.testing.assert_array_equal(
        removed,
        [1.0, 2.0],
    )

    assert "x" not in events


# ============================================================
# Dictionary-like interface
# ============================================================


def test_getitem(sample_events):
    """Branches are accessible with [] syntax."""

    np.testing.assert_array_equal(
        sample_events["energy"],
        [1.0, 2.0, 3.0, 4.0],
    )


def test_setitem():
    """Branches can be created using [] assignment."""

    events = Events()

    events["x"] = np.array(
        [1.0, 2.0]
    )

    assert "x" in events


def test_delitem():
    """Branches can be deleted using del."""

    events = Events(
        {
            "x": np.array(
                [1.0, 2.0]
            )
        }
    )

    del events["x"]

    assert "x" not in events


def test_contains(sample_events):

    assert "energy" in sample_events
    assert "does_not_exist" not in sample_events


def test_iteration(sample_events):

    assert list(sample_events) == [
        "energy",
        "particle_id",
        "p4",
    ]


def test_keys(sample_events):

    assert list(
        sample_events.keys()
    ) == [
        "energy",
        "particle_id",
        "p4",
    ]


def test_values(sample_events):

    values = list(
        sample_events.values()
    )

    assert len(values) == 3


def test_items(sample_events):

    items = list(
        sample_events.items()
    )

    assert len(items) == 3

    assert items[0][0] == "energy"


def test_len(sample_events):

    assert len(sample_events) == 4


# ============================================================
# Multidimensional branches
# ============================================================


def test_multidimensional_branch():

    p4 = np.zeros(
        (10, 4),
        dtype=np.float64,
    )

    events = Events(
        {
            "p4": p4
        }
    )

    assert events.n_events == 10

    assert events["p4"].shape == (
        10,
        4,
    )


def test_higher_dimensional_branch():

    p4 = np.zeros(
        (100, 3, 4),
        dtype=np.float64,
    )

    events = Events(
        {
            "p4": p4
        }
    )

    assert events.n_events == 100

    assert events["p4"].shape == (
        100,
        3,
        4,
    )


# ============================================================
# select
# ============================================================


def test_select(sample_events):

    selected = sample_events.select(
        [
            "energy",
            "p4",
        ]
    )

    assert selected.branches == (
        "energy",
        "p4",
    )

    assert selected.n_events == 4


def test_select_preserves_metadata(sample_events):

    selected = sample_events.select(
        ["energy"]
    )

    assert (
        selected.metadata
        == sample_events.metadata
    )


def test_select_unknown_branch(sample_events):

    with pytest.raises(KeyError):

        sample_events.select(
            ["unknown"]
        )


def test_select_copy(sample_events):

    selected = sample_events.select(
        ["energy"],
        copy=True,
    )

    selected["energy"][0] = 999.0

    assert (
        sample_events["energy"][0]
        == 1.0
    )


# ============================================================
# copy
# ============================================================


def test_deep_copy(sample_events):

    copied = sample_events.copy(
        deep=True
    )

    copied["energy"][0] = 999.0

    assert (
        sample_events["energy"][0]
        == 1.0
    )


def test_shallow_copy(sample_events):

    copied = sample_events.copy(
        deep=False
    )

    copied["energy"][0] = 999.0

    assert (
        sample_events["energy"][0]
        == 999.0
    )


def test_copy_metadata_is_independent(sample_events):

    copied = sample_events.copy()

    copied.metadata["new"] = 123

    assert (
        "new"
        not in sample_events.metadata
    )


# ============================================================
# as_dict
# ============================================================


def test_as_dict(sample_events):

    data = sample_events.as_dict()

    assert set(data) == {
        "energy",
        "particle_id",
        "p4",
    }


def test_as_dict_copy(sample_events):

    data = sample_events.as_dict(
        copy=True
    )

    data["energy"][0] = 999.0

    assert (
        sample_events["energy"][0]
        == 1.0
    )


# ============================================================
# repr
# ============================================================


def test_repr(sample_events):

    text = repr(sample_events)

    assert "Events" in text
    assert "n_events=4" in text
    assert "energy" in text
    assert "p4" in text


# ============================================================
# NPZ I/O
# ============================================================


def test_npz_roundtrip(sample_events, tmp_path):
    """Complete Events -> NPZ -> Events round-trip."""

    filename = (
        tmp_path / "events.npz"
    )

    sample_events.save_npz(
        filename
    )

    loaded = Events.load_npz(
        filename
    )

    assert_events_equal(
        sample_events,
        loaded,
    )


def test_npz_roundtrip_uncompressed(
    sample_events,
    tmp_path,
):
    """Uncompressed NPZ files also round-trip."""

    filename = (
        tmp_path
        / "events_uncompressed.npz"
    )

    sample_events.save_npz(
        filename,
        compressed=False,
    )

    loaded = Events.load_npz(
        filename
    )

    assert_events_equal(
        sample_events,
        loaded,
    )


def test_npz_preserves_dtype(
    sample_events,
    tmp_path,
):

    filename = (
        tmp_path / "dtype.npz"
    )

    sample_events.save_npz(
        filename
    )

    loaded = Events.load_npz(
        filename
    )

    assert (
        loaded["energy"].dtype
        == np.float64
    )

    assert (
        loaded["particle_id"].dtype
        == np.int32
    )


def test_npz_preserves_shapes(
    sample_events,
    tmp_path,
):

    filename = (
        tmp_path / "shape.npz"
    )

    sample_events.save_npz(
        filename
    )

    loaded = Events.load_npz(
        filename
    )

    assert (
        loaded["p4"].shape
        == (4, 4)
    )


def test_npz_without_metadata(
    tmp_path,
):
    """
    Plain NPZ files without physanalysis metadata
    can still be loaded.
    """

    filename = (
        tmp_path / "plain.npz"
    )

    x = np.array(
        [1.0, 2.0, 3.0]
    )

    y = np.array(
        [10, 20, 30],
        dtype=np.int32,
    )

    np.savez(
        filename,
        x=x,
        y=y,
    )

    loaded = Events.load_npz(
        filename
    )

    np.testing.assert_array_equal(
        loaded["x"],
        x,
    )

    np.testing.assert_array_equal(
        loaded["y"],
        y,
    )

    assert loaded.metadata == {}


def test_npz_non_serializable_metadata(
    tmp_path,
):

    events = Events(
        {
            "x": np.array(
                [1.0, 2.0]
            )
        },
        metadata={
            "bad": {1, 2, 3}
        },
    )

    filename = (
        tmp_path / "bad.npz"
    )

    with pytest.raises(
        TypeError,
        match="JSON serializable",
    ):

        events.save_npz(
            filename
        )


# ============================================================
# ROOT I/O
# ============================================================


def test_root_roundtrip(
    sample_events,
    tmp_path,
):
    """Complete Events -> ROOT -> Events round-trip."""

    pytest.importorskip(
        "uproot"
    )

    filename = (
        tmp_path / "events.root"
    )

    sample_events.save_root(
        filename
    )

    loaded = Events.load_root(
        filename
    )

    assert_events_equal(
        sample_events,
        loaded,
    )


def test_root_custom_tree_name(
    sample_events,
    tmp_path,
):

    pytest.importorskip(
        "uproot"
    )

    filename = (
        tmp_path
        / "custom_tree.root"
    )

    sample_events.save_root(
        filename,
        tree_name="physics",
    )

    loaded = Events.load_root(
        filename,
        tree_name="physics",
    )

    assert_events_equal(
        sample_events,
        loaded,
    )


def test_root_preserves_dtype(
    sample_events,
    tmp_path,
):

    pytest.importorskip(
        "uproot"
    )

    filename = (
        tmp_path / "dtype.root"
    )

    sample_events.save_root(
        filename
    )

    loaded = Events.load_root(
        filename
    )

    assert (
        loaded["energy"].dtype
        == np.float64
    )

    assert (
        loaded["particle_id"].dtype
        == np.int32
    )


def test_root_preserves_shapes(
    sample_events,
    tmp_path,
):

    pytest.importorskip(
        "uproot"
    )

    filename = (
        tmp_path / "shape.root"
    )

    sample_events.save_root(
        filename
    )

    loaded = Events.load_root(
        filename
    )

    assert (
        loaded["p4"].shape
        == (4, 4)
    )


def test_root_non_serializable_metadata(
    tmp_path,
):

    pytest.importorskip(
        "uproot"
    )

    events = Events(
        {
            "x": np.array(
                [1.0, 2.0]
            )
        },
        metadata={
            "bad": {1, 2, 3}
        },
    )

    filename = (
        tmp_path / "bad.root"
    )

    with pytest.raises(
        TypeError,
        match="JSON serializable",
    ):

        events.save_root(
            filename
        )


def test_root_missing_tree(
    sample_events,
    tmp_path,
):

    uproot = pytest.importorskip(
        "uproot"
    )

    filename = (
        tmp_path / "missing.root"
    )

    with uproot.recreate(
        filename
    ) as root_file:

        root_file["other"] = {
            "x": np.array(
                [1.0, 2.0]
            )
        }

    with pytest.raises(KeyError):

        Events.load_root(
            filename,
            tree_name="events",
        )


# ============================================================
# Reserved names / validation
# ============================================================


def test_reserved_npz_metadata_name(
    tmp_path,
):

    events = Events(
        {
            "__physlab_metadata__":
                np.array(
                    [1.0, 2.0]
                )
        }
    )

    with pytest.raises(ValueError):

        events.save_npz(
            tmp_path
            / "reserved.npz"
        )


def test_invalid_root_tree_name(
    sample_events,
    tmp_path,
):

    pytest.importorskip(
        "uproot"
    )

    with pytest.raises(ValueError):

        sample_events.save_root(
            tmp_path / "test.root",
            tree_name="",
        )


def test_reserved_root_tree_name(
    sample_events,
    tmp_path,
):

    pytest.importorskip(
        "uproot"
    )

    with pytest.raises(ValueError):

        sample_events.save_root(
            tmp_path / "test.root",
            tree_name=(
                "__physlab_metadata__"
            ),
        )


# ============================================================
# filter
# ============================================================


def test_filter(sample_events):
    """Boolean filtering is applied to every branch."""

    mask = np.array(
        [True, False, True, False]
    )

    selected = sample_events.filter(mask)

    assert selected.n_events == 2

    assert (
        selected.branches
        == sample_events.branches
    )

    np.testing.assert_array_equal(
        selected["energy"],
        np.array([1.0, 3.0]),
    )

    np.testing.assert_array_equal(
        selected["particle_id"],
        np.array([11, 211]),
    )

    np.testing.assert_array_equal(
        selected["p4"],
        sample_events["p4"][mask],
    )


def test_filter_from_expression(sample_events):
    """A branch expression can directly define the mask."""

    selected = sample_events.filter(
        sample_events["energy"] > 2.0
    )

    np.testing.assert_array_equal(
        selected["energy"],
        np.array([3.0, 4.0]),
    )

    np.testing.assert_array_equal(
        selected["particle_id"],
        np.array([211, 2212]),
    )


def test_filter_preserves_metadata(sample_events):
    """Filtering preserves event metadata."""

    mask = np.array(
        [True, False, True, False]
    )

    selected = sample_events.filter(mask)

    assert (
        selected.metadata
        == sample_events.metadata
    )


def test_filter_metadata_independent(sample_events):
    """Filtered metadata are an independent dictionary."""

    mask = np.array(
        [True, False, True, False]
    )

    selected = sample_events.filter(mask)

    selected.metadata["new"] = 123

    assert (
        "new"
        not in sample_events.metadata
    )


def test_filter_all(sample_events):
    """A fully true mask retains every event."""

    mask = np.ones(
        sample_events.n_events,
        dtype=bool,
    )

    selected = sample_events.filter(mask)

    assert_events_equal(
        sample_events,
        selected,
    )


def test_filter_none(sample_events):
    """A fully false mask produces an empty event sample."""

    mask = np.zeros(
        sample_events.n_events,
        dtype=bool,
    )

    selected = sample_events.filter(mask)

    assert selected.n_events == 0

    assert (
        selected.branches
        == sample_events.branches
    )

    assert selected["energy"].shape == (0,)
    assert selected["particle_id"].shape == (0,)
    assert selected["p4"].shape == (0, 4)


def test_filter_wrong_length(sample_events):
    """Mask length must equal the number of events."""

    mask = np.array(
        [True, False]
    )

    with pytest.raises(
        ValueError,
        match="expected 4",
    ):
        sample_events.filter(mask)


def test_filter_requires_one_dimension(sample_events):
    """The event mask must be one-dimensional."""

    mask = np.array(
        [
            [True, False],
            [True, False],
        ]
    )

    with pytest.raises(
        ValueError,
        match="one-dimensional",
    ):
        sample_events.filter(mask)


def test_filter_requires_boolean_mask(sample_events):
    """Integer indices are not silently interpreted as masks."""

    mask = np.array(
        [1, 0, 1, 0]
    )

    with pytest.raises(
        ValueError,
        match="boolean",
    ):
        sample_events.filter(mask)


def test_filter_preserves_dtype(sample_events):
    """Filtering must not alter branch dtypes."""

    mask = np.array(
        [True, False, True, False]
    )

    selected = sample_events.filter(mask)

    for name in sample_events.branches:

        assert (
            selected[name].dtype
            == sample_events[name].dtype
        )


def test_filter_preserves_trailing_dimensions(sample_events):
    """Only the event dimension is filtered."""

    mask = np.array(
        [True, False, True, False]
    )

    selected = sample_events.filter(mask)

    assert selected["p4"].shape == (2, 4)
