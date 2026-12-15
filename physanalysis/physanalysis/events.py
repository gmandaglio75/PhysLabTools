"""Event-wise named NumPy array container for physanalysis."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np

from ._root import check_format, read_table, write_table


class Events:
    """
    Container of named NumPy arrays sharing the same event dimension.

    Every stored branch must have the same length along axis 0.

    Branches may have arbitrary trailing dimensions, e.g.

        (N,)
        (N, 4)
        (N, n_particles, 4)

    Parameters
    ----------
    data : mapping, optional
        Initial mapping:
            name -> array-like

    metadata : mapping, optional
        Small descriptive information associated with the sample.
        Metadata do not participate in the event-length constraint.
    """

    # Written inside data files: these keep the original package name so that
    # files saved before the renaming can still be read.
    _NPZ_METADATA_KEY = "__physlab_metadata__"
    _ROOT_METADATA_TREE = "__physlab_metadata__"
    _ROOT_METADATA_BRANCH = "json"

    def __init__(self, data=None, *, metadata=None):

        self._data = {}

        self.metadata = (
            {}
            if metadata is None
            else dict(metadata)
        )

        if data is not None:

            if not isinstance(data, Mapping):
                raise TypeError(
                    "data must be a mapping of "
                    "branch names to arrays."
                )

            for name, values in data.items():
                self[name] = values

    # ---------------------------------------------------------
    # Validation
    # ---------------------------------------------------------

    @staticmethod
    def _validate_name(name):
        """
        Check that a branch name is a non-empty string.
        """

        if not isinstance(name, str) or not name:
            raise ValueError(
                "Branch names must be non-empty strings."
            )

    @staticmethod
    def _as_event_array(values):
        """
        Convert values to a NumPy array and check that
        an event dimension exists.
        """

        array = np.asarray(values)

        if array.ndim == 0:
            raise ValueError(
                "A branch must have an event "
                "dimension (axis 0)."
            )

        return array

    # ---------------------------------------------------------
    # Properties
    # ---------------------------------------------------------

    @property
    def n_events(self):
        """
        Number of events stored in the container.
        """

        if not self._data:
            return 0

        return len(
            next(iter(self._data.values()))
        )

    @property
    def branches(self):
        """
        Tuple containing branch names
        in insertion order.
        """

        return tuple(self._data.keys())

    # ---------------------------------------------------------
    # Data manipulation
    # ---------------------------------------------------------

    def add(self, name, values, *, copy=False):
        """
        Add or replace a branch.

        The first branch defines the number of events.
        Every subsequent branch must have the same
        length along axis 0.

        Parameters
        ----------
        name : str
            Branch name.

        values : array-like
            Values associated with the branch.

        copy : bool, default=False
            If True, store an independent copy.

        Returns
        -------
        self
        """

        self._validate_name(name)

        array = self._as_event_array(values)

        if self._data and len(array) != self.n_events:
            raise ValueError(
                f"Branch '{name}' has {len(array)} events; "
                f"expected {self.n_events}."
            )

        self._data[name] = (
            array.copy()
            if copy
            else array
        )

        return self

    def remove(self, name):
        """
        Remove and return a branch.
        """

        return self._data.pop(name)

    def select(self, names, *, copy=False):
        """
        Return a new Events object containing
        only the selected branches.

        Parameters
        ----------
        names : iterable of str
            Branches to retain.

        copy : bool, default=False
            If True, copy the arrays.

        Returns
        -------
        Events
        """

        names = list(names)

        missing = [
            name
            for name in names
            if name not in self._data
        ]

        if missing:
            raise KeyError(
                f"Unknown branches: {missing}"
            )

        data = {
            name: (
                self._data[name].copy()
                if copy
                else self._data[name]
            )
            for name in names
        }

        return Events(
            data,
            metadata=self.metadata.copy(),
        )

    def filter(self, mask, *, copy=True):
        """
        Return a new Events object containing only events
        selected by a boolean mask.
    
        The same mask is applied along axis 0 to every branch.

        Parameters
        ----------
        mask : array-like of bool
            One-dimensional boolean mask with length equal
            to the number of events.

        copy : bool, default=True
            If True, explicitly copy the selected arrays.

        Returns
        -------
        Events
            New Events object containing the selected events.

        Raises
        ------
        ValueError
            If the mask is not one-dimensional, is not boolean,
            or its length differs from the number of events.
    """

        mask = np.asarray(mask)

        if mask.ndim != 1:
            raise ValueError(
                "mask must be a one-dimensional boolean array."
            )

        if mask.dtype.kind != "b":
            raise ValueError(
                "mask must contain boolean values."
            )

        if len(mask) != self.n_events:
            raise ValueError(
                f"mask has length {len(mask)}; "
                f"expected {self.n_events}."
            )

        data = {}

        for name, values in self._data.items():

            selected = values[mask]

            if copy:
                selected = selected.copy()

            data[name] = selected

        return Events(
            data,
            metadata=self.metadata.copy(),
        )

    def copy(self, *, deep=True):
        """
        Return a copy of the Events object.

        Parameters
        ----------
        deep : bool, default=True
            If True, branch arrays are copied.
        """

        return Events(
            {
                name: (
                    values.copy()
                    if deep
                    else values
                )
                for name, values
                in self._data.items()
            },
            metadata=self.metadata.copy(),
        )

    def as_dict(self, *, copy=False):
        """
        Return branches as a standard Python dictionary.

        Parameters
        ----------
        copy : bool, default=False
            If True, return copies of the arrays.
        """

        return {
            name: (
                values.copy()
                if copy
                else values
            )
            for name, values
            in self._data.items()
        }

    # ---------------------------------------------------------
    # NPZ I/O
    # ---------------------------------------------------------

    def save_npz(self, filename, *, compressed=True):
        """
        Save events to a NumPy NPZ file.

        Branch arrays are stored using their branch names.
        Metadata are stored as JSON.

        Parameters
        ----------
        filename : str or path-like
            Output file.

        compressed : bool, default=True
            Use ``numpy.savez_compressed`` if True.
        """

        filename = Path(filename)

        if self._NPZ_METADATA_KEY in self._data:
            raise ValueError(
                f"Branch name '{self._NPZ_METADATA_KEY}' "
                "is reserved for NPZ metadata."
            )

        try:
            metadata_json = json.dumps(self.metadata)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "Events metadata must be JSON serializable."
            ) from exc

        payload = dict(self._data)

        payload[self._NPZ_METADATA_KEY] = np.asarray(
            metadata_json
        )

        save = (
            np.savez_compressed
            if compressed
            else np.savez
        )

        save(filename, **payload)

    @classmethod
    def load_npz(cls, filename):
        """
        Load an Events object from an NPZ file created
        by :meth:`save_npz`.

        Parameters
        ----------
        filename : str or path-like
            Input NPZ file.

        Returns
        -------
        Events
            Reconstructed event container.
        """

        filename = Path(filename)

        with np.load(filename, allow_pickle=False) as archive:

            data = {}

            for name in archive.files:

                if name == cls._NPZ_METADATA_KEY:
                    continue

                data[name] = np.array(
                    archive[name],
                    copy=True,
                )

            if cls._NPZ_METADATA_KEY in archive.files:

                raw_metadata = archive[
                    cls._NPZ_METADATA_KEY
                ]

                metadata_json = str(
                    raw_metadata.item()
                )

                metadata = json.loads(
                    metadata_json
                )

            else:
                # Compatibility with plain NPZ files
                # containing only event branches.
                metadata = {}

        return cls(
            data,
            metadata=metadata,
        )

    # ---------------------------------------------------------
    # ROOT I/O
    # ---------------------------------------------------------

    @staticmethod
    def _import_uproot():
        """
        Import uproot only when ROOT I/O is requested.
        """

        try:
            import uproot
        except ImportError as exc:
            raise ImportError(
                "ROOT I/O requires the optional dependency "
                "'uproot'. Install physanalysis with:\n\n"
                '    pip install -e ".[root]"\n'
            ) from exc

        return uproot

    def save_root(self, filename, *, tree_name="events", format="ttree"):
        """
        Save events to a ROOT file using uproot.

        Event arrays are written to ``tree_name``.
        Metadata are stored separately as JSON.

        Parameters
        ----------
        filename : str or path-like
            Output ROOT file.

        tree_name : str, default="events"
            Name of the ROOT event tree.

        format : {"ttree", "rntuple"}, default="ttree"
            Storage format. RNTuple is the successor of TTree; it needs a
            recent ROOT and is not readable as a TTree.
        """

        format = check_format(format)
        uproot = self._import_uproot()

        filename = Path(filename)

        if not isinstance(tree_name, str) or not tree_name:
            raise ValueError(
                "tree_name must be a non-empty string."
            )

        if tree_name == self._ROOT_METADATA_TREE:
            raise ValueError(
                f"tree_name '{tree_name}' is reserved "
                "for physanalysis metadata."
            )

        try:
            metadata_json = json.dumps(self.metadata)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "Events metadata must be JSON serializable."
            ) from exc

        with uproot.recreate(filename) as root_file:

            if self._data:
                write_table(root_file, tree_name, self._data, format)

            # Store metadata outside the event tree.
            write_table(
                root_file,
                self._ROOT_METADATA_TREE,
                {
                    self._ROOT_METADATA_BRANCH:
                        np.asarray([metadata_json])
                },
                format,
            )

    @classmethod
    def load_root(cls, filename, *, tree_name="events"):
        """
        Load an Events object from a ROOT file.

        TTree and RNTuple are both supported and recognized automatically.

        Parameters
        ----------
        filename : str or path-like
            Input ROOT file.

        tree_name : str, default="events"
            Name of the ROOT event tree.

        Returns
        -------
        Events
            Reconstructed event container.
        """

        uproot = cls._import_uproot()

        filename = Path(filename)

        if not isinstance(tree_name, str) or not tree_name:
            raise ValueError(
                "tree_name must be a non-empty string."
            )

        with uproot.open(filename) as root_file:

            if tree_name not in root_file:
                raise KeyError(
                    f"ROOT tree '{tree_name}' "
                    f"not found in '{filename}'."
                )

            tree = root_file[tree_name]

            data = read_table(tree)

            metadata = {}

            if cls._ROOT_METADATA_TREE in root_file:

                metadata_tree = root_file[
                    cls._ROOT_METADATA_TREE
                ]

                metadata_array = read_table(metadata_tree)[
                    cls._ROOT_METADATA_BRANCH
                ]

                if len(metadata_array) > 0:

                    raw = metadata_array[0]

                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8")

                    metadata = json.loads(
                        str(raw)
                    )

        return cls(
            data,
            metadata=metadata,
        )

    # ---------------------------------------------------------
    # Dictionary-like interface
    # ---------------------------------------------------------

    def keys(self):
        """Return branch names."""

        return self._data.keys()

    def values(self):
        """Return branch arrays."""

        return self._data.values()

    def items(self):
        """Return branch name/array pairs."""

        return self._data.items()

    def __len__(self):
        """Return the number of events."""

        return self.n_events

    def __contains__(self, name):
        """Test whether a branch exists."""

        return name in self._data

    def __getitem__(self, name):
        """
        Access a branch using:

            events["px"]
        """

        return self._data[name]

    def __setitem__(self, name, values):
        """
        Add or replace a branch using:

            events["px"] = px
        """

        self.add(name, values)

    def __delitem__(self, name):
        """
        Delete a branch using:

            del events["px"]
        """

        del self._data[name]

    def __iter__(self):
        """Iterate over branch names."""

        return iter(self._data)

    def __repr__(self):

        description = ", ".join(
            f"{name}:{values.shape}"
            for name, values
            in self._data.items()
        )

        return (
            f"Events("
            f"n_events={self.n_events}, "
            f"branches=[{description}])"
        )


__all__ = ["Events"]
