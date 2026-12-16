# File

[Indice](README.md)

| Formato | Quando usarlo |
|---|---|
| NPZ | per lavorare in Python; non richiede altro |
| ROOT | per scambiare dati con ROOT; richiede `pip install "./physanalysis[root]"` |

## NPZ

```python
import numpy as np
from physanalysis import Events, Histogram1D, Histogram2D

rng = np.random.default_rng(0)
h = Histogram1D(rng.normal(size=1000), bins=40, range=(-4, 4))
h.save("istogramma.npz")
h = Histogram1D.load("istogramma.npz")

h2 = Histogram2D(rng.normal(size=500), rng.normal(size=500), bins=(20, 20))
h2.save("istogramma2d.npz")
h2 = Histogram2D.load("istogramma2d.npz")

eventi = Events({"massa": rng.normal(3.1, 0.03, 100)}, metadata={"run": 42})
eventi.save_npz("eventi.npz")
eventi = Events.load_npz("eventi.npz")
```

Le funzioni `save_histogram`, `load_histogram`, `save_histogram2d` e `load_histogram2d` fanno lo stesso lavoro. I file creati con i vecchi nomi dei pacchetti si leggono ancora.

## ROOT

```python
from physanalysis.io import (
    histogram_from_root, histogram_to_root, histogram2d_from_root, histogram2d_to_root,
)

histogram_to_root(h, "istogramma.root", "massa")         # TH1D
h = histogram_from_root("istogramma.root", "massa")
histogram2d_to_root(h2, "istogramma2d.root", "piano")    # TH2D
h2 = histogram2d_from_root("istogramma2d.root", "piano")

eventi.save_root("eventi.root", tree_name="dati")        # TTree
eventi = Events.load_root("eventi.root", tree_name="dati")
```

- **Scrivere un file ROOT sostituisce quello esistente** con lo stesso nome.
- `Histogram1D` conserva contenuti, errori, underflow e overflow. `Histogram2D` non ha bin esterni: quelli di un TH2 vengono ignorati.
- `save_root(..., format="rntuple")` usa RNTuple, il successore di TTree, e richiede `uproot` 5.6 o successivo. `load_root` riconosce da solo il formato.
- Per leggere RNTuple scritti da versioni recenti di ROOT può servire `uproot` 5.7, che richiede Python 3.10.
