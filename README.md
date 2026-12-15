# physkit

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

## Tests

With both packages and `pytest` installed:

```bash
(cd physlab && python -m pytest)
(cd physplot && python -m pytest)
```

## License

MIT, as declared in each package's `pyproject.toml`.
