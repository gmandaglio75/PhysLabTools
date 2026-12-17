# Documentazione di PhysLabTools

PhysLabTools contiene due pacchetti Python per la fisica, installabili separatamente:

- **`physanalysis`** analizza i dati: istogrammi, fit, numeri casuali, statistica, cinematica.
- **`physcanvas`** disegna i grafici, con uno stile ispirato a ROOT e basato su Matplotlib.

Non serve avere ROOT installato.

## Le pagine

| Pagina | Contenuto |
|---|---|
| [Istogrammi](istogrammi.md) | `Histogram1D`, `Histogram2D`, efficienze |
| [Punti sperimentali](punti.md) | `Graph1D`: punti con errori |
| [Funzioni e numeri casuali](funzioni.md) | `Function1D`, `gaus`, `expo`, `pol1`…, `GetRandom` |
| [Fit](fit.md) | fit di istogrammi, di punti e di dati non binnati |
| [Statistica](statistica.md) | intervalli, limiti (Feldman-Cousins, CLs), toy Monte Carlo, sistematiche |
| [Cinematica ed eventi](cinematica.md) | quadrivettori, spazio delle fasi, `Events` |
| [File](file.md) | salvataggio in NPZ e ROOT |
| [Grafici](grafici.md) | `physcanvas`: canvas, stili, oggetti, esportazione |
| [Per chi viene da ROOT](da-root.md) | corrispondenze e differenze |
| [Bignami](bignami.md) | classi, metodi e argomenti, senza spiegazioni |
| [Sviluppo](sviluppo.md) | come ampliare pacchetti e documentazione |

Per imparare con un esempio completo conviene partire dai notebook: [La vita media del muone](../notebooks_ita/01_vita_media_muone.ipynb), [Segnale su fondo](../notebooks_ita/02_segnale_su_fondo.ipynb), [L'U-boson nascosto nel fondo](../notebooks_ita/03_limite_u_boson.ipynb) e [Il decadimento del muone](../notebooks_ita/04_decadimento_muone.ipynb), basato su calcoli e codici di Alessandro Pilloni. Ci sono anche [in inglese](../notebooks_eng/).

Questa documentazione è disponibile anche [in inglese](../docs_eng/README.md).

## Installazione

Serve Python 3.9 o successivo. I pacchetti non sono ancora su PyPI: si installano da GitHub (occorre `git`).

```bash
pip install "physanalysis @ git+https://github.com/gmandaglio75/PhysLabTools#subdirectory=physanalysis"
pip install "physcanvas @ git+https://github.com/gmandaglio75/PhysLabTools#subdirectory=physcanvas"
```

Da una copia locale del repository:

```bash
pip install ./physanalysis ./physcanvas
```

> Non usare `pip install physlab` o `physplot`, i vecchi nomi: su PyPI appartengono ad altri autori.

Alcune funzioni richiedono dipendenze facoltative, che si aggiungono tra parentesi quadre, per esempio `pip install "./physanalysis[root]"`.

| Pacchetto | Opzione | Serve per |
|---|---|---|
| `physanalysis` | `root` | leggere e scrivere file ROOT |
| `physanalysis` | `odr` | fit con errori su x senza `scipy.odr`, ormai deprecato (Python 3.10+) |
| `physcanvas` | `html` | grafici HTML interattivi |
| `physcanvas` | `gif` | animazioni |
| `physcanvas` | `notebook` | `HistWidget` in Jupyter |

## Primo esempio

```python
import numpy as np
from physanalysis import Histogram1D, gaus

rng = np.random.default_rng(1)
h = Histogram1D(rng.normal(5, 0.5, 1000), bins=50, range=(0, 10))

fit = h.Fit(gaus)
print(fit.report())

ax = h.Draw("E")              # dati e curva del fit
ax.set_xlabel("x")
```

In Jupyter il grafico compare da solo. In uno script aggiungi `import matplotlib.pyplot as plt` e `plt.show()`.

## Convenzioni

- **Array.** Dati, conteggi e parametri sono array NumPy.
- **Modelli.** Una funzione da fittare ha sempre la forma `f(x, parametro1, parametro2, ...)`.
- **Errori.** Gli intervalli sono a 1σ (68,27%), se non indicato diversamente.
- **Quadrivettori.** L'ordine è `(E, px, py, pz)`, con c = 1.
- **Numeri casuali.** L'argomento `rng` accetta un seme o un `numpy.random.Generator`. Con lo stesso seme si ottengono gli stessi numeri.
- **Maiuscole.** I metodi con l'iniziale maiuscola (`Fit`, `Draw`, `Eval`) riprendono nomi e significato di ROOT; gli altri seguono lo stile di Python.

In Python puoi sempre leggere la descrizione di un oggetto con `help(Histogram1D)`.
