# PhysLabTools

[![Tests](https://github.com/gmandaglio75/PhysLabTools/actions/workflows/tests.yml/badge.svg)](https://github.com/gmandaglio75/PhysLabTools/actions/workflows/tests.yml)

Python tools for physics analysis and plotting. This repository contains two
independent packages, each of which can be installed and used on its own:

| Package | Version | Description |
|---|---|---|
| [`physanalysis`](physanalysis/) | 0.5.0 | Physics analysis toolkit: histograms, fits, random generation, kinematics |
| [`physcanvas`](physcanvas/) | 0.3.1 | ROOT-inspired physics plotting on top of Matplotlib |

Some `physcanvas` features, such as computing a `ParameterScan` from a fit, use
`physanalysis` when it is installed.

## Installation

Requires Python 3.9 or later. From the root of the repository:

```bash
pip install ./physanalysis                 # analysis only
pip install ./physcanvas                   # plotting only
pip install ./physanalysis ./physcanvas    # both
```

The packages are not on PyPI yet. Install `physanalysis` before using the
`physanalysis` or `all` extras of `physcanvas`.

## Documentation

The full documentation is on the [website](https://gmandaglio75.github.io/PhysLabTools/)
and in this repository, in [English](docs_eng/README.md) and [Italian](docs/README.md): histograms,
functions, fits, statistics, kinematics, files, plots, a guide for ROOT users
and notes for contributors. All its examples are run by the automatic tests.

## Tutorials

Teaching notebooks, in Italian, are in [`notebooks`](notebooks/):

- [La vita media del muone](notebooks/01_vita_media_muone.ipynb): histograms,
  chi-square and Poisson fits with few events, and toy Monte Carlo studies.
- [Segnale su fondo](notebooks/02_segnale_su_fondo.ipynb): signal and background
  fits, significance, the look-elsewhere effect and Feldman-Cousins limits.

## Tests

With both packages, their optional dependencies and `pytest` installed:

```bash
(cd physanalysis && python -m pytest)
(cd physcanvas && python -m pytest)
python -m pytest docs
```

## Earlier names

This project was previously called physkit, and its packages `physlab` (now
`physanalysis`) and `physplot` (now `physcanvas`). The packages with the old
names on PyPI are unrelated projects by other authors. Data files saved with
the old packages can still be read.

## License

MIT, see [LICENSE](LICENSE).
