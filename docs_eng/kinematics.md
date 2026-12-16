# Kinematics and events

[Index](README.md)

Four-vectors are arrays ordered as `(E, px, py, pz)`, with c = 1. The last dimension must be 4: `(4,)` for one particle, `(N, 4)` for N events.

## Functions of four-vectors

```python
import numpy as np
from physanalysis import four_vector, invariant_mass, pt, eta, delta_r

p1 = four_vector(5.0, 1.0, 2.0, 3.0)
p2 = four_vector(4.0, -1.0, 0.5, 2.0)
invariant_mass(p1, p2)                   # mass of the system; accepts more particles
pt(p1), eta(p1), delta_r(p1, p2)
```

| Function | Result |
|---|---|
| `four_vector(E, px, py, pz)` | builds one or more four-vectors |
| `spatial(p)`, `momentum(p)`, `momentum2(p)` | spatial part, magnitude of the momentum, its square |
| `minkowski_dot(p, q)` | scalar product, metric (+, −, −, −) |
| `mass(p)`, `mass2(p)` | mass and squared mass |
| `invariant_mass(p, q, ...)`, `invariant_mass2(...)` | invariant mass of the sum |
| `pt(p)`, `phi(p)`, `theta(p)` | transverse momentum, azimuthal angle, polar angle |
| `eta(p)`, `rapidity(p)` | pseudorapidity and rapidity |
| `delta_phi(p, q)`, `delta_r(p, q)` | angular separations |
| `transverse_mass(p, q)` | transverse mass |
| `beta(p)`, `gamma(v)` | velocity (vector) and Lorentz factor; `gamma` takes a velocity |
| `boost(p, v)`, `boost_to_rest(p, reference)` | Lorentz transformations |

`mass` returns NaN for space-like vectors.

```python
from physanalysis import beta, boost, boost_to_rest

at_rest = boost_to_rest(p1, p1)          # (m, 0, 0, 0)
boost(at_rest, beta(p1))                 # p1 again
```

## `LorentzVector`

Convenient for a single particle. For many events use arrays, which are much faster.

```python
from physanalysis import LorentzVector

a = LorentzVector(5.0, 1.0, 2.0, 3.0)
b = LorentzVector.from_array(p2)
(a + b).mass
```

Properties: `E`, `px`, `py`, `pz`, `p`, `pt`, `mass`, `theta`, `phi`, `eta`, `rapidity`, `beta`, `gamma`. Methods: `boost(v)`, `+`, `-`.

## `GenPhaseSpace`: decays

Generates n-body decays according to phase space, like `TGenPhaseSpace`.

```python
from physanalysis import GenPhaseSpace

gen = GenPhaseSpace([3.0, 0, 0, 0], [0.1396, 0.1396, 0.4976], rng=42)
events = gen.generate_unweighted(500)    # shape (500, 3, 4)
m12 = invariant_mass(events[:, 0], events[:, 1])
gen.check_conservation(events)           # True

momenta, weights = gen.generate(500)     # weighted events
```

A matrix element adds the dynamics. It receives an event of shape `(particles, 4)` and returns a non-negative number. The [fourth notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/04_muon_decay.ipynb) shows its effect on muon decay.

```python
def resonance(event):
    m = invariant_mass(event[0], event[1])
    return 1 / ((m - 0.77) ** 2 + 0.075**2)

momenta, weights = gen.generate_weighted(500, matrix_element=resonance)
unweighted = gen.generate_unweighted(200, matrix_element=resonance,
                                     matrix_element_max=1 / 0.075**2)
```

| Method | Use |
|---|---|
| `set_decay(parent, masses)` | changes the decay |
| `generate_one()`, `get_decay(i)` | one event; particle i of the last event |
| `generate(n)`, `generate_weighted(n)` | weighted events |
| `generate_unweighted(n, return_trials=, max_trials=)` | events all with the same weight |
| `generate_events(n)` | like `generate`, but returns an `Events` object |
| `generate_to_file(n, file)` | many events, in batches, to a ROOT file |
| `save(file, events, weights)`, `load(file)` | NPZ or ROOT, according to the extension |
| `get_nt()`, `get_weight_max()`, `check_conservation(events)` | information and check |

For ROOT users, `SetDecay`, `Generate`, `GetDecay`, `GetNt`, `GetWtMax` and `GenerateUnweighted` also exist.

> If you use `generate`, remember to pass the weights to the histograms: `Histogram1D(m, weights=weights)`.

## `Events`: event tables

Collects several arrays with the same number of events, like the branches of a `TTree`.

```python
from physanalysis import Events

table = Events({"m12": m12}, metadata={"energy": 3.0})
table["p"] = events                      # also arrays with more dimensions
table.n_events, table.branches

selection = table.filter(table["m12"] > 1.0)
only_masses = table.select(["m12"])
```

| Method | Use |
|---|---|
| `add(name, values)`, `remove(name)` | adds or removes a branch |
| `filter(mask)`, `select(names)` | chooses events or branches, in a new object |
| `keys()`, `values()`, `items()`, `as_dict()` | access as for a dictionary |
| `copy()` | copy |
| `save_npz`, `load_npz`, `save_root`, `load_root` | see [Files](files.md) |
