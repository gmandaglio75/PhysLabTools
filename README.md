# physkit

[![Tests](https://github.com/gmandaglio75/physkit/actions/workflows/tests.yml/badge.svg)](https://github.com/gmandaglio75/physkit/actions/workflows/tests.yml)

Python tools for physics analysis and plotting. This repository contains two
independent packages, each of which can be installed and used on its own:

| Package | Version | Description |
|---|---|---|
| [`physlab`](physlab/) | 0.4.0 | Physics analysis toolkit: histograms, fits, random generation, kinematics |
| [`physplot`](physplot/) | 0.3.0 | ROOT-inspired physics plotting on top of Matplotlib |

Some `physplot` features, such as computing a `ParameterScan` from a fit, use
`physlab` when it is installed.

## Installation

Requires Python 3.9 or later. From the root of the repository:

```bash
pip install ./physlab      # analysis only
pip install ./physplot     # plotting only
pip install ./physlab ./physplot   # both
```

Install from this repository: the packages named `physkit`, `physlab` and
`physplot` on PyPI are unrelated projects by other authors. For the same
reason, install `physlab` before using the `physlab` or `all` extras of
`physplot`.

## Tests

With both packages and `pytest` installed:

```bash
(cd physlab && python -m pytest)
(cd physplot && python -m pytest)
```

## License

MIT, see [LICENSE](LICENSE).
