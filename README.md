# PhysLabTools

[![Tests](https://github.com/gmandaglio75/PhysLabTools/actions/workflows/tests.yml/badge.svg)](https://github.com/gmandaglio75/PhysLabTools/actions/workflows/tests.yml)

Python tools for physics analysis and plotting. This repository contains two
independent packages, each of which can be installed and used on its own:

| Package | Version | Description |
|---|---|---|
| [`physanalysis`](physanalysis/) | 0.13.0 | Physics analysis toolkit: histograms, fits, random generation, kinematics |
| [`physcanvas`](physcanvas/) | 0.8.0 | ROOT-inspired physics plotting on top of Matplotlib |

Some `physcanvas` features, such as computing a `ParameterScan` from a fit, use
`physanalysis` when it is installed.

## Installation

Requires Python 3.9 or later. Both packages are on PyPI:

```bash
pip install physanalysis physcanvas            # both
pip install --upgrade physanalysis physcanvas  # update to the latest version
```

From a local copy of the repository, run from its root:

```bash
pip install ./physanalysis ./physcanvas
```

## Documentation

The full documentation is on the [website](https://gmandaglio75.github.io/PhysLabTools/)
and in this repository, in [English](docs_eng/README.md) and [Italian](docs_ita/README.md): histograms,
functions, fits, statistics, kinematics, files, plots, a guide for ROOT users
and notes for contributors. All its examples are run by the automatic tests.

Beginners can start from the step-by-step manual, in [English](docs_eng/manual-1-first-steps.md)
and [Italian](docs_ita/manuale-1-primi-passi.md): nine chapters, from the first
histogram to kinematics and live plots, with the figures drawn by their examples.

To read offline, the documentation is also published as PDF, rebuilt with every change:
[English](https://gmandaglio75.github.io/PhysLabTools/pdf/PhysLabTools-eng.pdf) and [Italian](https://gmandaglio75.github.io/PhysLabTools/pdf/PhysLabTools-ita.pdf), or only the manual,
in [English](https://gmandaglio75.github.io/PhysLabTools/pdf/PhysLabTools-manual-eng.pdf) and [Italian](https://gmandaglio75.github.io/PhysLabTools/pdf/PhysLabTools-manuale-ita.pdf).

## Tutorials

Teaching notebooks, in English ([`notebooks_eng`](notebooks_eng/)) and Italian
([`notebooks_ita`](notebooks_ita/)):

- The muon lifetime ([English](notebooks_eng/01_muon_lifetime.ipynb),
  [Italian](notebooks_ita/01_vita_media_muone.ipynb)): histograms, chi-square and
  Poisson fits with few events, and toy Monte Carlo studies.
- Signal and background ([English](notebooks_eng/02_signal_and_background.ipynb),
  [Italian](notebooks_ita/02_segnale_su_fondo.ipynb)): signal and background fits,
  significance, the look-elsewhere effect and Feldman-Cousins limits.
- The U boson hidden in the background ([English](notebooks_eng/03_u_boson_limit.ipynb),
  [Italian](notebooks_ita/03_limite_u_boson.ipynb)): CLs upper limits for a hidden
  peak, from events to cross section and coupling, inspired by the KLOE search.
- Muon decay ([English](notebooks_eng/04_muon_decay.ipynb),
  [Italian](notebooks_ita/04_decadimento_muone.ipynb)): phase space and dynamics in
  a Dalitz plot, the electron spectrum and the lifetime from the Fermi constant.
  Based on calculations and code by Alessandro Pilloni.
- The gamma spectrum ([English](notebooks_eng/05_gamma_spectrum.ipynb),
  [Italian](notebooks_ita/05_spettro_gamma.ipynb)): peak search, fits of several
  peaks, energy calibration, an unknown source and the resolution of a NaI detector.
- The plateau curve of a scintillator ([English](notebooks_eng/06_scintillator_efficiency.ipynb),
  [Italian](notebooks_ita/06_efficienza_scintillatore.ipynb)): fitting an efficiency
  with the binomial likelihood, starting values, local minima, the working voltage.
- Reflection from glass and Brewster's angle ([English](notebooks_eng/07_brewster_reflection.ipynb),
  [Italian](notebooks_ita/07_riflessione_brewster.ipynb)): a function whose domain depends
  on a parameter, limits and starting values, the chi-square without and with errors on
  x and y. A reanalysis of an exercise from the book by Vasi, Wanderlingh and Mandaglio,
  *Open Source Tools for Physics Data Analysis* (Springer, 2026).
- Animation ([English](notebooks_eng/08_animation.ipynb),
  [Italian](notebooks_ita/08_animazione.ipynb)): plots that update, from drawing games
  to a small online monitor for a data acquisition system, in Python and in ROOT.
- Background from the sidebands ([English](notebooks_eng/09_sideband_background.ipynb),
  [Italian](notebooks_ita/09_fondo_bande_laterali.ipynb)): the background and its error
  from the data, limits and p-values along a spectrum, systematic errors, and what
  happens when the resolution is too broad.

## Tests

With both packages, their optional dependencies and `pytest` installed:

```bash
(cd physanalysis && python -m pytest)
(cd physcanvas && python -m pytest)
python -m pytest docs_ita
```

## Earlier names

This project was previously called physkit, and its packages `physlab` (now
`physanalysis`) and `physplot` (now `physcanvas`). The packages with the old
names on PyPI are unrelated projects by other authors. Data files saved with
the old packages can still be read.

## License

MIT, see [LICENSE](LICENSE).
