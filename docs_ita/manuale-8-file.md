# Manuale 8: salvare e riprendere il lavoro

[Indice](README.md) · Capitolo precedente: [Cinematica](manuale-7-cinematica.md)

Un'analisi raramente si fa in una volta sola. In quest'ultimo capitolo salviamo istogrammi e tabelle di eventi per riprenderli in seguito, scambiamo dati con ROOT, leggiamo misure da Excel ed esportiamo le figure.

| Formato | Quando usarlo |
|---|---|
| NPZ | per continuare in Python; non richiede altro |
| ROOT | per scambiare dati con ROOT; richiede `pip install "./physanalysis[root]"` |

## Istogrammi in NPZ

NPZ è il formato di NumPy. Un istogramma salvato conserva tutto: bordi, contenuti, errori ed eventi fuori intervallo.

```python
import numpy as np
from physanalysis import Events, Histogram1D, gaus

rng = np.random.default_rng(42)
h = Histogram1D(rng.normal(2.006, 0.05, 300), bins=20, range=(1.8, 2.2))
h.save("periodi.npz")

ripreso = Histogram1D.load("periodi.npz")
print(ripreso)
print(np.array_equal(ripreso.counts, h.counts), np.array_equal(ripreso.errors, h.errors))
```

```text
Histogram1D(n_bins=20, entries=300, sumw=300.0, underflow=0.0, overflow=0.0)
True True
```

Lo stesso vale per `Histogram2D`, con `save` e `load`. Un istogramma ripreso si fitta e si disegna come l'originale: `ripreso.Fit(gaus)`.

## Tabelle di eventi

Per gli eventi conviene salvare la tabella completa, non gli istogrammi: si potranno cambiare tagli e bin senza rigenerare o rileggere i dati.

```python
eventi = Events({"periodo": rng.normal(2.006, 0.05, 1000),
                 "lunghezza": rng.normal(1.000, 0.002, 1000)},
                metadata={"pendolo": "aula 3", "data": "2026-12-20"})
eventi.save_npz("pendolo.npz")

ripresi = Events.load_npz("pendolo.npz")
print(ripresi.n_events, ripresi.branches, ripresi.metadata)
```

```text
1000 ('periodo', 'lunghezza') {'pendolo': 'aula 3', 'data': '2026-12-20'}
```

## Scambiare dati con ROOT

Con l'opzione `root` installata, istogrammi e tabelle si scrivono e si leggono in file ROOT, senza bisogno di ROOT:

```python
from physanalysis.io import histogram_from_root, histogram_to_root

histogram_to_root(h, "analisi.root", "periodi")          # diventa un TH1D
da_root = histogram_from_root("analisi.root", "periodi")
print(da_root)

eventi.save_root("eventi.root", tree_name="misure")      # diventa un TTree
print(Events.load_root("eventi.root", tree_name="misure").branches)
```

```text
Histogram1D(n_bins=20, entries=300, sumw=300.0, underflow=0.0, overflow=0.0)
('periodo', 'lunghezza')
```

- **Scrivere un file ROOT sostituisce quello esistente** con lo stesso nome.
- In ROOT il file si apre come al solito: `TFile f("analisi.root"); periodi->Draw();`.
- `histogram_from_root` legge anche gli istogrammi `TH1` creati da ROOT.

## Leggere le misure da Excel

Le misure di laboratorio finiscono spesso in un foglio Excel. Salvato come CSV da un Excel in italiano, il file usa il punto e virgola tra le colonne e la virgola decimale:

```python
from pathlib import Path
from physanalysis import Graph1D

Path("pendolo.csv").write_text("""\
L [m];T [s];eL [m];eT [s]
0,400;1,266;0,002;0,004
0,599;1,555;0,002;0,004
0,799;1,791;0,002;0,004
1,000;2,009;0,002;0,004
1,199;2,196;0,002;0,004
""", encoding="utf-8")

misure = Graph1D.from_file("pendolo.csv", delimiter=";", decimal=",", skiprows=1)
print(misure.x, misure.y)
```

```text
[0.4   0.599 0.799 1.    1.199] [1.266 1.555 1.791 2.009 2.196]
```

- **`skiprows=1`** salta la riga d'intestazione, che non comincia con `#`.
- **Le colonne** sono `x y ex ey`; per sceglierne altre, `columns=(0, 1, 3)` le indica contando da 0.
- Un CSV salvato da un Excel in inglese usa la virgola tra le colonne e il punto decimale: basta `delimiter=","`.

## Esportare le figure

`c.save` sceglie il formato dall'estensione, e accetta più file in una volta:

```python
from physcanvas import Canvas, HistPlot, export_html

with Canvas(style="publication") as c:
    c.draw(HistPlot(h, label="misure").color("black"), option="E")
    c.x_title("Periodo [s]")
    c.legend()
    c.save(["periodo.pdf", "periodo.png"], dpi=200)
    export_html(c, "periodo", title="Periodo del pendolo")
```

| Formato | Per |
|---|---|
| PDF, SVG | tesi, articoli e LaTeX: sono vettoriali, nitidi a ogni ingrandimento |
| PNG | presentazioni e pagine web; `dpi=` ne fissa la risoluzione |
| HTML | una pagina in cui ingrandire e spostare il grafico; richiede l'opzione `html` |

## Dove andare adesso

Hai visto tutti gli strumenti principali. Per continuare:

- **I notebook** mostrano analisi complete: [la vita media del muone](../notebooks_ita/01_vita_media_muone.ipynb), [segnale su fondo](../notebooks_ita/02_segnale_su_fondo.ipynb), [il limite sull'U-boson](../notebooks_ita/03_limite_u_boson.ipynb) e [il decadimento del muone](../notebooks_ita/04_decadimento_muone.ipynb).
- **Le pagine di riferimento** spiegano ogni opzione: comincia dall'[indice](README.md).
- **Il [bignami](bignami.md)** elenca classi, metodi e argomenti in una pagina.
- **Chi conosce ROOT** trova le corrispondenze in [Per chi viene da ROOT](da-root.md).

## Riepilogo

| Per | Codice |
|---|---|
| salvare e riprendere un istogramma | `h.save("h.npz")`, `Histogram1D.load("h.npz")` |
| salvare e riprendere eventi | `eventi.save_npz(...)`, `Events.load_npz(...)` |
| file ROOT | `histogram_to_root`, `histogram_from_root`, `save_root`, `load_root` |
| CSV di Excel | `Graph1D.from_file(file, delimiter=";", decimal=",", skiprows=1)` |
| figure | `c.save(["f.pdf", "f.png"])`, `export_html(c, "f")` |

Tutti i dettagli sono nella pagina [File](file.md).
