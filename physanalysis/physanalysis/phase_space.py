"""N-body relativistic phase-space generation for physanalysis.

The implementation follows the Raubold-Lynch / GENBOD construction used by
ROOT TGenPhaseSpace, with four-vectors ordered as (E, px, py, pz).
"""

from __future__ import annotations

import numpy as np
from ._root import check_format, read_table, write_table
from .events import Events

from .vectors import mass, mass2


class GenPhaseSpace:
    """Generate weighted n-body decays with a constant matrix element.

    Parameters
    ----------
    parent : array-like, shape (4,), optional
        Parent four-vector in the convention (E, px, py, pz).
    masses : array-like, shape (n,), optional
        Final-state masses. At least two particles are required.
    rng : None, int or numpy.random.Generator, optional
        Random-number generator or seed.

    Notes
    -----
    ``generate`` returns the same kind of unnormalised phase-space weight as
    ROOT's TGenPhaseSpace default mode. For a two-body decay the weight is 1.
    """

    def __init__(self, parent=None, masses=None, rng=None):
        self.rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.parent = None
        self.masses = None
        self.parent_mass = None
        self.available_energy = None
        self.weight_max_factor = None
        self._last_event = None
        self._last_weight = None

        if (parent is None) != (masses is None):
            raise ValueError("parent and masses must be supplied together.")
        if parent is not None:
            self.set_decay(parent, masses)

    @staticmethod
    def _pdk(a, b, c):
        """Two-body momentum for a -> b + c, evaluated stably."""
        a = np.asarray(a, dtype=float)
        if np.any(a <= 0.0):
            raise ValueError("The decaying invariant mass must be positive.")
        x = (a - b - c) * (a + b + c) * (a - b + c) * (a + b - c)
        scale = np.maximum(a**4, 1.0)
        x = np.where((x < 0.0) & (x >= -1e-13 * scale), 0.0, x)
        if np.any(x < 0.0):
            raise ValueError("Kinematically forbidden two-body splitting.")
        return np.sqrt(x) / (2.0 * a)

    def set_decay(self, parent, masses):
        """Configure the parent four-vector and final-state masses.

        Returns
        -------
        bool
            True when the configuration is accepted. Invalid configurations
            raise ValueError rather than returning False.
        """
        parent = np.asarray(parent, dtype=float)
        masses = np.asarray(masses, dtype=float)

        if parent.shape != (4,):
            raise ValueError("parent must have shape (4,) in (E, px, py, pz) order.")
        if not np.all(np.isfinite(parent)):
            raise ValueError("parent contains non-finite components.")
        if masses.ndim != 1 or masses.size < 2:
            raise ValueError("masses must be a one-dimensional array with at least two entries.")
        if not np.all(np.isfinite(masses)) or np.any(masses < 0.0):
            raise ValueError("Final-state masses must be finite and non-negative.")
        if parent[0] <= 0.0 or mass2(parent) <= 0.0:
            raise ValueError("parent must be a future-directed time-like four-vector.")

        M = float(mass(parent))
        available = M - float(np.sum(masses))
        tolerance = 1e-13 * max(M, 1.0)
        if available < -tolerance:
            raise ValueError(
                f"Decay forbidden: parent mass {M:g} is smaller than "
                f"sum of daughter masses {np.sum(masses):g}."
            )
        if available <= tolerance:
            raise ValueError("Decay is exactly at threshold; phase-space volume is zero.")

        self.parent = parent.copy()
        self.masses = masses.copy()
        self.parent_mass = M
        self.available_energy = available
        self.weight_max_factor = self._calculate_weight_max_factor()
        self._last_event = None
        self._last_weight = None
        return True

    def _require_configuration(self):
        if self.parent is None:
            raise RuntimeError("Call set_decay(parent, masses) before generating events.")

    def _calculate_weight_max_factor(self):
        """Return ROOT-compatible reciprocal product used to scale weights."""
        emmax = self.available_energy + self.masses[0]
        emmin = 0.0
        product = 1.0
        for i in range(1, self.masses.size):
            emmin += self.masses[i - 1]
            emmax += self.masses[i]
            product *= float(self._pdk(emmax, emmin, self.masses[i]))
        return 1.0 / product

    def _intermediate_masses(self):
        """Generate ordered intermediate cluster masses for one event."""
        n = self.masses.size
        r = np.empty(n, dtype=float)
        r[0] = 0.0
        r[-1] = 1.0
        if n > 2:
            r[1:-1] = np.sort(self.rng.random(n - 2))
        return np.cumsum(self.masses) + r * self.available_energy

    def _random_direction(self):
        cos_theta = self.rng.uniform(-1.0, 1.0)
        sin_theta = np.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
        phi = self.rng.uniform(0.0, 2.0 * np.pi)
        return np.array(
            [sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta],
            dtype=float,
        )

    @staticmethod
    def _boost_from_rest(p, frame, frame_mass):
        """Boost p from the rest frame of a system to the frame where it is ``frame``.

        The mass of the system is known, so gamma = E/m and gamma*beta = p/m
        need no 1 - beta**2, which loses precision when beta is close to 1.
        """
        gamma = frame[0] / frame_mass
        u = frame[1:] / frame_mass
        up = np.dot(u, p[1:])
        return np.concatenate(([gamma * p[0] + up], p[1:] + (up / (gamma + 1.0) + p[0]) * u))

    def generate_one(self):
        """Generate one weighted n-body decay.

        Returns
        -------
        momenta : numpy.ndarray, shape (n_particles, 4)
            Daughter four-vectors in the laboratory frame.
        weight : float
            Unnormalised phase-space weight, bounded by 1 up to roundoff.
        """
        self._require_configuration()
        n = self.masses.size
        inv_mass = self._intermediate_masses()

        pd = np.empty(n - 1, dtype=float)
        for i in range(n - 1):
            pd[i] = self._pdk(inv_mass[i + 1], inv_mass[i], self.masses[i + 1])
        weight = float(self.weight_max_factor * np.prod(pd))

        daughters = np.zeros((n, 4), dtype=float)
        cluster = self.parent.copy()

        # Sequential factorisation:
        # C_i -> daughter_i + C_{i-1}, descending from i=n-1 to 1.
        for i in range(n - 1, 0, -1):
            p_abs = pd[i - 1]
            direction = self._random_direction()
            p3 = p_abs * direction

            daughter_rest = np.concatenate(
                ([np.sqrt(self.masses[i] ** 2 + p_abs**2)], p3)
            )
            residual_rest = np.concatenate(
                ([np.sqrt(inv_mass[i - 1] ** 2 + p_abs**2)], -p3)
            )

            daughters[i] = self._boost_from_rest(daughter_rest, cluster, inv_mass[i])
            cluster = self._boost_from_rest(residual_rest, cluster, inv_mass[i])

        daughters[0] = cluster
        self._last_event = daughters.copy()
        self._last_weight = weight
        return daughters, weight

    def generate(self, size=1):
        """Generate one or more weighted events.

        Parameters
        ----------
        size : int, default 1
            Number of events.

        Returns
        -------
        momenta : numpy.ndarray
            Shape ``(size, n_particles, 4)``.
        weights : numpy.ndarray
            Shape ``(size,)``.
        """
        self._require_configuration()
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
            raise ValueError("size must be a positive integer.")

        events = np.empty((size, self.masses.size, 4), dtype=float)
        weights = np.empty(size, dtype=float)
        for i in range(size):
            events[i], weights[i] = self.generate_one()
        return events, weights

    def generate_events(self, n_events):
        """
        Generate phase-space events and return them as an Events object.

        Parameters
        ----------
        n_events : int
            Number of events to generate.

        Returns
        -------
        Events
            Event container with branches:

            - ``p``:
            four-momenta with shape
            ``(n_events, n_particles, 4)``

            - ``weight``:
            phase-space weights with shape
            ``(n_events,)``

            Generator information is stored in ``metadata``.
        """

        momenta, weights = self.generate(n_events)

     #   metadata = {
     #       "generator": "GenPhaseSpace",
     #       "n_particles": int(self.nt),
     #   }


        metadata = {
            "generator": "GenPhaseSpace",
            "n_particles": int(self.GetNt()),
        }

        return Events(
            {
                "p": momenta,
                "weight": weights,
            },
            metadata=metadata,
        )

    def generate_weighted(self, size=1, *, matrix_element=None):
        """Generate events and optionally multiply weights by |M|^2."""
        events, weights = self.generate(size)
        if matrix_element is not None:
            dynamic = np.asarray([matrix_element(event) for event in events], dtype=float)
            if dynamic.shape != weights.shape or np.any(~np.isfinite(dynamic)) or np.any(dynamic < 0):
                raise ValueError("matrix_element must return one finite non-negative value per event.")
            weights = weights * dynamic
        return events, weights

    def generate_unweighted(self, size=1, *, return_trials=False, max_trials=None, matrix_element=None, matrix_element_max=None):
        """Generate unweighted n-body phase-space events by accept-reject.

        Each weighted event produced by :meth:`generate_one` has a weight
        ``0 <= w <= 1`` in the default constant-matrix-element convention.
        The event is accepted when a uniform random number ``u`` satisfies
        ``u < w``. Accepted events therefore have unit statistical weight.

        Parameters
        ----------
        size : int, default 1
            Number of accepted events requested.
        return_trials : bool, default False
            If True, also return the total number of proposed events.
        max_trials : int or None, default None
            Safety limit on the total number of proposals. If None, no
            explicit limit is imposed.

        Returns
        -------
        momenta : numpy.ndarray, shape (size, n_particles, 4)
            Accepted daughter four-vectors in the laboratory frame.
        trials : int, optional
            Returned only when ``return_trials=True``.

        Notes
        -----
        Unlike :meth:`generate`, this method does not return an array of
        event weights: all accepted events have equal weight.
        """
        self._require_configuration()

        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
            raise ValueError("size must be a positive integer.")

        if max_trials is not None:
            if (
                isinstance(max_trials, bool)
                or not isinstance(max_trials, (int, np.integer))
                or max_trials < size
            ):
                raise ValueError("max_trials must be an integer >= size, or None.")

        events = np.empty((size, self.masses.size, 4), dtype=float)
        accepted = 0
        trials = 0

        while accepted < size:
            if max_trials is not None and trials >= max_trials:
                raise RuntimeError(
                    f"Could not generate {size} unweighted events within "
                    f"max_trials={max_trials}. Accepted {accepted}."
                )

            event, weight = self.generate_one()
            trials += 1

            if matrix_element is not None:
                if matrix_element_max is None or matrix_element_max <= 0:
                    raise ValueError("matrix_element_max must be positive when matrix_element is supplied.")
                dynamic_weight = float(matrix_element(event))
                if not np.isfinite(dynamic_weight) or dynamic_weight < 0:
                    raise ValueError("matrix_element must return a finite non-negative |M|^2.")
                if dynamic_weight > matrix_element_max * (1.0 + 1e-12):
                    raise RuntimeError("matrix_element exceeded matrix_element_max; unweighting would be biased.")
                weight *= dynamic_weight / matrix_element_max

            # Allow only tiny numerical excursions above the theoretical bound.
            if weight < 0.0 or weight > 1.0 + 1e-12:
                raise RuntimeError(
                    f"Generated phase-space weight {weight} lies outside [0, 1]."
                )

            probability = min(weight, 1.0)
            if self.rng.random() < probability:
                events[accepted] = event
                accepted += 1

        # generate_one() leaves the last proposed event in _last_event.
        # Make GetDecay refer instead to the last ACCEPTED event.
        self._last_event = events[-1].copy()
        self._last_weight = 1.0

        if return_trials:
            return events, trials
        return events

    # Convenient explicit alias.
    GenerateUnweighted = generate_unweighted

    def save(self, filename, events, weights=None, *, tree_name="Events", compressed=False, format="ttree"):
        """Save generated events to NPZ or ROOT according to filename suffix.

        Parameters
        ----------
        filename : str or path-like
            Output filename ending in ``.npz`` or ``.root``.
        events : array-like, shape (n_events, n_particles, 4)
            Four-momenta in the package convention (E, px, py, pz).
        weights : array-like, optional
            Event weights. Omit for an unweighted sample.
        tree_name : str, default "Events"
            ROOT tree name; ignored for NPZ.
        compressed : bool, default False
            For NPZ, use ``np.savez_compressed`` when True.
        format : {"ttree", "rntuple"}, default "ttree"
            ROOT storage format; ignored for NPZ.
        """
        format = check_format(format)
        self._require_configuration()
        from pathlib import Path

        filename = Path(filename)
        events = np.asarray(events, dtype=float)
        if events.ndim != 3 or events.shape[1:] != (self.masses.size, 4):
            raise ValueError(
                f"events must have shape (n_events, {self.masses.size}, 4)."
            )
        if not np.all(np.isfinite(events)):
            raise ValueError("events contain non-finite values.")

        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if weights.shape != (events.shape[0],):
                raise ValueError("weights must have shape (n_events,).")
            if not np.all(np.isfinite(weights)):
                raise ValueError("weights contain non-finite values.")

        suffix = filename.suffix.lower()
        if suffix == ".npz":
            payload = {
                "events": events,
                "parent": self.parent,
                "masses": self.masses,
                "weighted": np.asarray(weights is not None, dtype=np.bool_),
                "four_vector_order": np.asarray("E,px,py,pz"),
            }
            if weights is not None:
                payload["weights"] = weights
            writer = np.savez_compressed if compressed else np.savez
            writer(filename, **payload)
            return filename

        if suffix == ".root":
            try:
                import uproot
            except ImportError as error:
                raise ImportError(
                    "Saving ROOT files requires uproot. Install physanalysis with "
                    "pip install -e '.[root]' or install uproot directly."
                ) from error

            branches = {}
            labels = ("E", "px", "py", "pz")
            for particle in range(self.masses.size):
                for component, label in enumerate(labels):
                    branches[f"p{particle}_{label}"] = events[:, particle, component]
            if weights is not None:
                branches["weight"] = weights

            # Metadata are stored as one-entry numeric arrays in a separate tree,
            # avoiding dependence on ROOT-specific object serialization.
            metadata = {
                "parent_E": np.asarray([self.parent[0]], dtype=float),
                "parent_px": np.asarray([self.parent[1]], dtype=float),
                "parent_py": np.asarray([self.parent[2]], dtype=float),
                "parent_pz": np.asarray([self.parent[3]], dtype=float),
                "n_particles": np.asarray([self.masses.size], dtype=np.int32),
                "weighted": np.asarray([weights is not None], dtype=np.bool_),
            }
            for particle, daughter_mass in enumerate(self.masses):
                metadata[f"mass_{particle}"] = np.asarray([daughter_mass], dtype=float)

            with uproot.recreate(filename) as root_file:
                write_table(root_file, tree_name, branches, format)
                write_table(root_file, f"{tree_name}_metadata", metadata, format)
            return filename

        raise ValueError("filename must end in '.npz' or '.root'.")

    @staticmethod
    def load(filename, *, tree_name="Events"):
        """Load events previously written by :meth:`save`.

        Returns
        -------
        events : numpy.ndarray
            Shape (n_events, n_particles, 4).
        weights : numpy.ndarray or None
            Event weights, or None for an unweighted sample.
        metadata : dict
            Parent four-vector, daughter masses and format information.
        """
        from pathlib import Path
        filename = Path(filename)
        suffix = filename.suffix.lower()

        if suffix == ".npz":
            with np.load(filename, allow_pickle=False) as data:
                events = np.asarray(data["events"], dtype=float)
                weights = np.asarray(data["weights"], dtype=float) if "weights" in data.files else None
                metadata = {
                    "parent": np.asarray(data["parent"], dtype=float),
                    "masses": np.asarray(data["masses"], dtype=float),
                    "weighted": bool(np.asarray(data["weighted"]).item()),
                    "four_vector_order": str(np.asarray(data["four_vector_order"]).item()),
                }
            return events, weights, metadata

        if suffix == ".root":
            try:
                import uproot
            except ImportError as error:
                raise ImportError("Loading ROOT files requires uproot.") from error

            with uproot.open(filename) as root_file:
                meta = read_table(root_file[f"{tree_name}_metadata"])
                n_particles = int(meta["n_particles"][0])
                tree = root_file[tree_name]
                arrays = read_table(tree)
                n_events = tree.num_entries
                events = np.empty((n_events, n_particles, 4), dtype=float)
                labels = ("E", "px", "py", "pz")
                for particle in range(n_particles):
                    for component, label in enumerate(labels):
                        events[:, particle, component] = arrays[f"p{particle}_{label}"]
                weights = np.asarray(arrays["weight"], dtype=float) if "weight" in arrays else None
                parent = np.array([
                    meta["parent_E"][0], meta["parent_px"][0],
                    meta["parent_py"][0], meta["parent_pz"][0]
                ], dtype=float)
                masses = np.array(
                    [meta[f"mass_{i}"][0] for i in range(n_particles)], dtype=float
                )
                metadata = {
                    "parent": parent,
                    "masses": masses,
                    "weighted": bool(meta["weighted"][0]),
                    "four_vector_order": "E,px,py,pz",
                }
            return events, weights, metadata

        raise ValueError("filename must end in '.npz' or '.root'.")

    def generate_to_file(
        self,
        size,
        filename,
        *,
        batch_size=100_000,
        tree_name="Events",
        unweighted=False,
        matrix_element=None,
        matrix_element_max=None,
        max_trials_per_batch=None,
        compression="zlib",
        compression_level=4,
        progress=False,
        overwrite=True,
        format="ttree",
    ):
        """Generate events in batches and write them directly to a ROOT file.

        Only one batch is held in memory. The output tree contains scalar
        branches ``p0_E``, ``p0_px``, ..., and ``weight`` for weighted samples.
        A second one-entry tree named ``<tree_name>_metadata`` stores the parent
        four-vector and daughter masses.

        Parameters
        ----------
        size : int
            Total number of final events to write.
        filename : str or path-like
            ROOT output filename. It must end in ``.root``.
        batch_size : int, default 100000
            Number of final events generated and appended per batch.
        tree_name : str, default "Events"
            Name of the output TTree or RNTuple.
        unweighted : bool, default False
            Generate accept-reject events with equal unit weight.
        matrix_element : callable, optional
            Function ``matrix_element(event)`` returning a non-negative factor
            proportional to |M|^2.
        matrix_element_max : float, optional
            Required for unweighted generation with ``matrix_element``.
        max_trials_per_batch : int, optional
            Safety limit passed to each unweighted batch.
        compression : {"zlib", "lzma", "lz4", "zstd", None}
            ROOT compression algorithm.
        compression_level : int, default 4
            Compression level accepted by the selected Uproot compressor.
        progress : bool or callable, default False
            If True, print progress after each batch. If callable, invoke it as
            ``progress(written, size)``.
        overwrite : bool, default True
            If False, refuse to replace an existing file.
        format : {"ttree", "rntuple"}, default "ttree"
            ROOT storage format of the events and metadata.

        Returns
        -------
        pathlib.Path
            Path of the completed ROOT file.
        """
        self._require_configuration()
        format = check_format(format)
        from pathlib import Path

        try:
            import uproot
        except ImportError as error:
            raise ImportError(
                "generate_to_file requires uproot. Install physanalysis with "
                "pip install -e '.[root]' or install uproot directly."
            ) from error

        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
            raise ValueError("size must be a positive integer.")
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, (int, np.integer))
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer.")
        if not isinstance(tree_name, str) or not tree_name.strip():
            raise ValueError("tree_name must be a non-empty string.")
        if matrix_element is not None and not callable(matrix_element):
            raise TypeError("matrix_element must be callable.")
        if unweighted and matrix_element is not None:
            if matrix_element_max is None or not np.isfinite(matrix_element_max) or matrix_element_max <= 0:
                raise ValueError(
                    "A finite positive matrix_element_max is required for "
                    "unweighted generation with matrix_element."
                )

        filename = Path(filename)
        if filename.suffix.lower() != ".root":
            raise ValueError("generate_to_file currently supports only '.root' files.")
        if filename.exists() and not overwrite:
            raise FileExistsError(f"File already exists: {filename}")
        filename.parent.mkdir(parents=True, exist_ok=True)

        compressors = {
            None: None,
            "none": None,
            "zlib": uproot.ZLIB,
            "lzma": uproot.LZMA,
            "lz4": uproot.LZ4,
            "zstd": uproot.ZSTD,
        }
        key = None if compression is None else str(compression).lower()
        if key not in compressors:
            raise ValueError("compression must be zlib, lzma, lz4, zstd, none, or None.")
        compressor = None if compressors[key] is None else compressors[key](compression_level)

        labels = ("E", "px", "py", "pz")
        metadata = {
            "parent_E": np.asarray([self.parent[0]], dtype=np.float64),
            "parent_px": np.asarray([self.parent[1]], dtype=np.float64),
            "parent_py": np.asarray([self.parent[2]], dtype=np.float64),
            "parent_pz": np.asarray([self.parent[3]], dtype=np.float64),
            "n_particles": np.asarray([self.masses.size], dtype=np.int32),
            "n_events": np.asarray([size], dtype=np.int64),
            "weighted": np.asarray([not unweighted], dtype=np.bool_),
            "has_matrix_element": np.asarray([matrix_element is not None], dtype=np.bool_),
        }
        for particle, daughter_mass in enumerate(self.masses):
            metadata[f"mass_{particle}"] = np.asarray([daughter_mass], dtype=np.float64)

        written = 0
        with uproot.recreate(filename, compression=compressor) as root_file:
            tree = None

            while written < size:
                current_size = min(int(batch_size), size - written)

                if unweighted:
                    events = self.generate_unweighted(
                        current_size,
                        max_trials=max_trials_per_batch,
                        matrix_element=matrix_element,
                        matrix_element_max=matrix_element_max,
                    )
                    weights = None
                else:
                    events, weights = self.generate_weighted(
                        current_size,
                        matrix_element=matrix_element,
                    )

                branches = {}
                for particle in range(self.masses.size):
                    for component, label in enumerate(labels):
                        branches[f"p{particle}_{label}"] = np.ascontiguousarray(
                            events[:, particle, component], dtype=np.float64
                        )
                if weights is not None:
                    branches["weight"] = np.ascontiguousarray(weights, dtype=np.float64)

                if tree is None:
                    tree = write_table(root_file, tree_name, branches, format)
                else:
                    tree.extend(branches)
                written += current_size

                if callable(progress):
                    progress(written, size)
                elif progress:
                    percentage = 100.0 * written / size
                    print(f"Written {written}/{size} events ({percentage:.1f}%)")

            write_table(root_file, f"{tree_name}_metadata", metadata, format)

        return filename

    def get_decay(self, index):
        """Return one daughter from the most recently generated event."""
        if self._last_event is None:
            raise RuntimeError("No event has been generated yet.")
        if not isinstance(index, (int, np.integer)) or not 0 <= index < self.masses.size:
            raise IndexError("Daughter index out of range.")
        return self._last_event[index].copy()

    def get_nt(self):
        """Return the number of final-state particles."""
        self._require_configuration()
        return int(self.masses.size)

    def get_weight_max(self):
        """Return the maximum generated weight (1 in the default convention)."""
        self._require_configuration()
        return 1.0

    def check_conservation(self, momenta=None, atol=1e-10, rtol=1e-10):
        """Check four-momentum conservation and daughter mass shells."""
        self._require_configuration()
        if momenta is None:
            if self._last_event is None:
                raise RuntimeError("No event has been generated yet.")
            momenta = self._last_event
        momenta = np.asarray(momenta, dtype=float)
        if momenta.shape[-2:] != (self.masses.size, 4):
            raise ValueError("momenta must have shape (..., n_particles, 4).")

        total_ok = np.allclose(np.sum(momenta, axis=-2), self.parent, atol=atol, rtol=rtol)
        # Compare energies: the mass of a light particle, sqrt(E^2 - p^2), amplifies roundoff.
        shell_energies = np.sqrt(np.sum(momenta[..., 1:] ** 2, axis=-1) + self.masses**2)
        masses_ok = np.allclose(momenta[..., 0], shell_energies, atol=atol, rtol=rtol)
        return bool(total_ok and masses_ok)

    # Familiar ROOT-style aliases.
    SetDecay = set_decay
    Generate = generate_one
    GetDecay = get_decay
    GetNt = get_nt
    GetWtMax = get_weight_max


__all__ = ["GenPhaseSpace"]
