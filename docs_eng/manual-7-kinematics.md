# Manual 7: kinematics

[Index](README.md) · Previous chapter: [Statistics](manual-6-statistics.md) · Next chapter: [Saving and resuming your work](manual-8-files.md)

In particle physics the measurements are four-vectors: energy and momentum of each particle. In this chapter we reconstruct the mass of a particle from its decay products, apply a Lorentz transformation and simulate a three-body decay, all the way to the Dalitz plot.

Units are GeV, with c = 1, and four-vectors are in the order `(E, px, py, pz)`.

## Four-vectors and invariant mass

A neutral pion decays into two photons. From their energies and directions we reconstruct the mass of the pion, the same in every reference frame:

```python
import numpy as np
from physanalysis import four_vector, invariant_mass, mass

photon1 = four_vector(0.60, 0.60, 0.0, 0.0)              # along x
angle = np.radians(15.8)                                 # opening angle between the photons
photon2 = four_vector(0.40, 0.40 * np.cos(angle), 0.40 * np.sin(angle), 0.0)

print(f"mass of a photon: {mass(photon1):.3f} GeV")
print(f"invariant mass of the two photons: {invariant_mass(photon1, photon2):.4f} GeV")
```

```text
mass of a photon: 0.000 GeV
invariant mass of the two photons: 0.1347 GeV
```

It is indeed the mass of the π⁰, 0.135 GeV: for two photons m² = 2E₁E₂(1 − cos θ). The functions also accept arrays of shape `(N, 4)`, that is N particles at once: the same line of code reconstructs the mass of millions of events.

## A moving particle

For a single particle `LorentzVector` is handier: it has mass, momentum, angles, β and γ as properties. A muon with 1 GeV of momentum:

```python
from physanalysis import LorentzVector

m_mu = 0.10566
muon = LorentzVector(np.sqrt(1.0**2 + m_mu**2), 0.0, 0.0, 1.0)
print(f"m = {muon.mass:.5f} GeV, p = {muon.p:.3f} GeV, γ = {muon.gamma:.2f}")
print(f"lifetime in the laboratory: {muon.gamma * 2.197:.1f} µs")
print(f"mean path: {muon.gamma * np.linalg.norm(muon.beta) * 2.197e-6 * 3e8:.0f} m")

at_rest = muon.boost(-muon.beta)                         # in the muon frame
print(f"at rest: E = {at_rest.E:.5f} GeV, p = {at_rest.p:.3f} GeV")
```

```text
m = 0.10566 GeV, p = 1.000 GeV, γ = 9.52
lifetime in the laboratory: 20.9 µs
mean path: 6238 m
at rest: E = 0.10566 GeV, p = 0.000 GeV
```

Time dilation takes the lifetime from 2.2 µs to about 21 µs: this is why muons produced high in the atmosphere reach the ground. `boost(v)` applies a Lorentz transformation with velocity v; with −β you move to the frame where the particle is at rest.

## A three-body decay

`GenPhaseSpace`, like ROOT's `TGenPhaseSpace`, generates decays distributed according to **phase space**, that is without dynamics. Take a D⁰ meson at rest decaying into K⁻ π⁺ π⁰:

```python
from physanalysis import GenPhaseSpace, Histogram2D, invariant_mass2

M_D, M_K, M_PI, M_PI0 = 1.8648, 0.4937, 0.1396, 0.1350
decay = GenPhaseSpace([M_D, 0, 0, 0], [M_K, M_PI, M_PI0], rng=8)
events = decay.generate_unweighted(20000)                # shape (20000, 3, 4)
print(events.shape, decay.check_conservation(events))

kaon, pion, pion0 = events[:, 0], events[:, 1], events[:, 2]
m2_kpi = invariant_mass2(kaon, pion)                     # GeV²
m2_pipi = invariant_mass2(pion, pion0)
```

```text
(20000, 3, 4) True
```

`check_conservation` checks that energy and momentum are conserved in every event. The middle index of `events` picks the particle, in the order of the masses.

## The Dalitz plot

Two squared invariant masses describe a three-body decay completely. In their plane, the **Dalitz plot**, phase space fills uniformly a region bounded by kinematics:

```python
from physcanvas import Canvas, Hist2DPlot

plane = ((0.3, 3.1), (0.0, 2.0))
dalitz = Histogram2D(m2_kpi, m2_pipi, bins=(60, 60), range=plane)

with Canvas() as c:
    c.draw(Hist2DPlot(dalitz).colorbar_title("Events"))
    c.x_title("m²(K⁻π⁺) [GeV²]")
    c.y_title("m²(π⁺π⁰) [GeV²]")
```

![Dalitz plot: phase space only](img/manual-7-dalitz.png)

## Adding dynamics

In reality the decay often goes through a **resonance**, for example the K*(892) decaying into K⁻π⁺. Dynamics enters as a *matrix element*: a function of the event that says how likely it is. With `generate_weighted` each event gets a weight proportional to that probability:

```python
M_KSTAR, GAMMA_KSTAR = 0.8955, 0.047

def resonance(event):
    m2 = invariant_mass2(event[0], event[1])
    width2 = (M_KSTAR * GAMMA_KSTAR) ** 2
    breit_wigner = width2 / ((m2 - M_KSTAR**2) ** 2 + width2)          # 1 at the peak
    return 0.2 + breit_wigner                            # plus a non-resonant part

momenta, weights = decay.generate_weighted(20000, matrix_element=resonance)
weights = weights * 20000 / weights.sum()                # 20000 events in total
dalitz_kstar = Histogram2D(invariant_mass2(momenta[:, 0], momenta[:, 1]),
                           invariant_mass2(momenta[:, 1], momenta[:, 2]),
                           bins=(60, 60), range=plane, weights=weights)

with Canvas() as c:
    c.draw(Hist2DPlot(dalitz_kstar).colorbar_title("Events"))
    c.x_title("m²(K⁻π⁺) [GeV²]")
    c.y_title("m²(π⁺π⁰) [GeV²]")
```

![Dalitz plot with the K* resonance](img/manual-7-dalitz-kstar.png)

The resonance appears as a vertical band at m² = 0.80 GeV², over the non-resonant part distributed like phase space. The weights were rescaled so that their sum is the number of events: only their ratios matter. **Weights must always be passed to histograms**, with `weights=`: without them you would see phase space again. If you need events that all have the same weight, like those of a real experiment, there is `generate_unweighted(n, matrix_element=..., matrix_element_max=...)`. The [fourth notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/04_muon_decay.ipynb) shows the effect of dynamics in muon decay.

## Event tables

`Events` collects several quantities for the same events, like the branches of a ROOT `TTree`. Events can be selected with a condition, like an analysis cut:

```python
from physanalysis import Events, Histogram1D

table = Events({"m2_kpi": m2_kpi, "m2_pipi": m2_pipi}, metadata={"decay": "D0 -> K- pi+ pi0"})
table["momenta"] = events                                # arrays with more dimensions too
print(table.n_events, table.branches)

cut = table.filter(table["m2_pipi"] > 1.0)
print(f"events with m²(π⁺π⁰) > 1 GeV²: {cut.n_events}")
projection = Histogram1D(cut["m2_kpi"], bins=40, range=(0.3, 3.1))
```

```text
20000 ('m2_kpi', 'm2_pipi', 'momenta')
events with m²(π⁺π⁰) > 1 GeV²: 6991
```

`filter` returns a new table with the events that satisfy the condition; `select(["m2_kpi"])` picks branches instead. In [chapter 8](manual-8-files.md) we will save the table to a file.

## Summary

| To | Code |
|---|---|
| a four-vector | `four_vector(E, px, py, pz)`, or `LorentzVector` |
| mass and invariant mass | `mass(p)`, `invariant_mass(p, q)`, `invariant_mass2` |
| boosts | `boost(p, v)`, `boost_to_rest(p, reference)`, `LorentzVector.boost` |
| decays | `GenPhaseSpace(parent, masses)`, `generate_unweighted(n)` |
| dynamics | `generate_weighted(n, matrix_element=)`, with `weights=` in histograms |
| 2D histograms | `Histogram2D(x, y)`, `Hist2DPlot` |
| tables | `Events({...})`, `filter`, `select` |

The other functions (pseudorapidity, transverse momentum, angular separations…) are on the [Kinematics and events](kinematics.md) page. Next chapter: [Saving and resuming your work](manual-8-files.md).
