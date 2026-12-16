# Files

[Index](README.md)

| Format | When to use it |
|---|---|
| NPZ | to work in Python; needs nothing else |
| ROOT | to exchange data with ROOT; requires `pip install "./physanalysis[root]"` |

## NPZ

```python
import numpy as np
from physanalysis import Events, Histogram1D, Histogram2D

rng = np.random.default_rng(0)
h = Histogram1D(rng.normal(size=1000), bins=40, range=(-4, 4))
h.save("histogram.npz")
h = Histogram1D.load("histogram.npz")

h2 = Histogram2D(rng.normal(size=500), rng.normal(size=500), bins=(20, 20))
h2.save("histogram2d.npz")
h2 = Histogram2D.load("histogram2d.npz")

events = Events({"mass": rng.normal(3.1, 0.03, 100)}, metadata={"run": 42})
events.save_npz("events.npz")
events = Events.load_npz("events.npz")
```

The functions `save_histogram`, `load_histogram`, `save_histogram2d` and `load_histogram2d` do the same job. Files created with the old package names can still be read.

## ROOT

```python
from physanalysis.io import (
    histogram_from_root, histogram_to_root, histogram2d_from_root, histogram2d_to_root,
)

histogram_to_root(h, "histogram.root", "mass")           # TH1D
h = histogram_from_root("histogram.root", "mass")
histogram2d_to_root(h2, "histogram2d.root", "plane")     # TH2D
h2 = histogram2d_from_root("histogram2d.root", "plane")

events.save_root("events.root", tree_name="data")        # TTree
events = Events.load_root("events.root", tree_name="data")
```

- **Writing a ROOT file replaces an existing one** with the same name.
- `Histogram1D` keeps contents, errors, underflow and overflow. `Histogram2D` has no outer bins: those of a TH2 are ignored.
- `save_root(..., format="rntuple")` uses RNTuple, the successor of TTree, and requires `uproot` 5.6 or later. `load_root` recognizes the format by itself.
- Reading RNTuples written by recent ROOT versions may require `uproot` 5.7, which needs Python 3.10.
