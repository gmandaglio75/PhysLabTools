"""Event tables in ROOT files, as TTree or RNTuple (private helpers)."""

from __future__ import annotations

import numpy as np

ROOT_FORMATS = ("ttree", "rntuple")


def check_format(format):
    """Return the normalized format name or raise ``ValueError``."""
    key = str(format).lower()
    if key not in ROOT_FORMATS:
        raise ValueError("format must be 'ttree' or 'rntuple'.")
    return key


def can_write_rntuple():
    """Whether the installed Uproot writes the final RNTuple format."""
    import uproot

    major, minor = uproot.__version__.split(".")[:2]
    return (int(major), int(minor)) >= (5, 6)


def write_table(root_file, name, data, format="ttree"):
    """Write named arrays as a TTree or RNTuple and return the writable table.

    The format is always requested explicitly: from version 5.7 on, plain
    assignment in Uproot writes an RNTuple instead of a TTree.
    """
    if check_format(format) == "rntuple":
        if not can_write_rntuple():
            raise ImportError(
                "Writing RNTuple requires uproot 5.6 or later: "
                "pip install --upgrade uproot"
            )
        return root_file.mkrntuple(name, data)
    try:
        return root_file.mktree(name, data)
    except TypeError:
        # Older Uproot: mktree accepts only types, and assignment makes a TTree.
        root_file[name] = data
        return root_file[name]


def _to_numpy(array):
    import awkward as ak

    try:
        return np.asarray(ak.to_numpy(array))
    except ValueError:  # variable-length entries
        result = np.empty(len(array), dtype=object)
        for i, entry in enumerate(array):
            result[i] = np.asarray(entry)
        return result


def read_table(table):
    """Read a TTree or RNTuple as a dictionary of NumPy arrays."""
    if "RNTuple" in type(table).__name__:
        try:
            arrays = table.arrays()
        except AssertionError as exc:
            # Raised by Uproot 5.6 for files written by recent ROOT versions.
            raise RuntimeError(
                "This uproot version cannot read the RNTuple. Upgrade to "
                "uproot 5.7 or later, which requires Python 3.10 or later."
            ) from exc
        return {name: _to_numpy(arrays[name]) for name in arrays.fields}
    return {
        name: np.asarray(values)
        for name, values in table.arrays(library="np").items()
    }
