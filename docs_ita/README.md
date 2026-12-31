# Documentazione di PhysLabTools

PhysLabTools contiene due pacchetti Python per la fisica, installabili separatamente:

- **`physanalysis`** analizza i dati: istogrammi, fit, numeri casuali, statistica, cinematica.
- **`physcanvas`** disegna i grafici, con uno stile ispirato a ROOT e basato su Matplotlib.

Non serve avere ROOT installato.

## Manuale passo passo

Per chi comincia: nove capitoli da leggere in ordine, con esempi da provare e le figure che producono.

| Capitolo | Che cosa si impara |
|---|---|
| [1. Primi passi](manuale-1-primi-passi.md) | riempire un istogramma, disegnarlo, fittarlo |
| [2. Grafici](manuale-2-grafici.md) | canvas, legende, griglie, rette di riferimento, stili, più riquadri |
| [3. Misure con errori](manuale-3-misure.md) | il pendolo: punti da file, linearizzazione, fit con errori su x e y, pull |
| [4. Funzioni e simulazioni](manuale-4-funzioni.md) | funzioni con parametri, somme, dati simulati |
| [5. Fit di istogrammi](manuale-5-fit-istogrammi.md) | segnale su fondo, eventi di segnale, Poisson contro chi quadro |
| [6. Statistica](manuale-6-statistica.md) | efficienze, significatività, limiti, profilo di verosimiglianza, toy Monte Carlo |
| [7. Cinematica](manuale-7-cinematica.md) | quadrivettori, boost, decadimenti, diagramma di Dalitz |
| [8. Salvare e riprendere il lavoro](manuale-8-file.md) | file NPZ e ROOT, CSV di Excel, esportazione delle figure |
| [9. Grafici dal vivo e monitor online](manuale-9-dal-vivo.md) | grafici che si aggiornano, animazioni e GIF, lo schema di una DAQ |

## Le pagine

| Pagina | Contenuto |
|---|---|
| [Istogrammi](istogrammi.md) | `Histogram1D`, `Histogram2D`, efficienze |
| [Punti sperimentali](punti.md) | `Graph1D`: punti con errori |
| [Funzioni e numeri casuali](funzioni.md) | `Function1D`, `gaus`, `expo`, `pol1`…, `GetRandom` |
| [Fit](fit.md) | fit di istogrammi, di punti e di dati non binnati |
| [Picchi](picchi.md) | fondo, ricerca e fit di più picchi in uno spettro |
| [Statistica](statistica.md) | intervalli, limiti (Feldman-Cousins, CLs), toy Monte Carlo, sistematiche |
| [Cinematica ed eventi](cinematica.md) | quadrivettori, spazio delle fasi, `Events` |
| [File](file.md) | salvataggio in NPZ e ROOT |
| [Grafici](grafici.md) | `physcanvas`: canvas, stili, animazioni, oggetti, esportazione |
| [Per chi viene da ROOT](da-root.md) | corrispondenze e differenze |
| [Bignami](bignami.md) | classi, metodi e argomenti, senza spiegazioni |
| [Sviluppo](sviluppo.md) | come ampliare pacchetti e documentazione |

Per imparare con un esempio completo conviene partire dai notebook: [La vita media del muone](../notebooks_ita/01_vita_media_muone.ipynb), [Segnale su fondo](../notebooks_ita/02_segnale_su_fondo.ipynb), [L'U-boson nascosto nel fondo](../notebooks_ita/03_limite_u_boson.ipynb) [Il decadimento del muone](../notebooks_ita/04_decadimento_muone.ipynb), basato su calcoli e codici di Alessandro Pilloni, [Lo spettro gamma](../notebooks_ita/05_spettro_gamma.ipynb), [La curva di plateau di uno scintillatore](../notebooks_ita/06_efficienza_scintillatore.ipynb), [La riflessione su un vetro e l'angolo di Brewster](../notebooks_ita/07_riflessione_brewster.ipynb), [Animazione: grafici che si aggiornano, dai giochi alla DAQ](../notebooks_ita/08_animazione.ipynb) e [Il fondo dalle bande laterali](../notebooks_ita/09_fondo_bande_laterali.ipynb). Ci sono anche [in inglese](../notebooks_eng/).

Questa documentazione è disponibile anche [in inglese](../docs_eng/README.md).

Per leggerla senza connessione o stamparla, scarica il PDF: [tutta la documentazione](https://gmandaglio75.github.io/PhysLabTools/pdf/PhysLabTools-ita.pdf) o [solo il manuale](https://gmandaglio75.github.io/PhysLabTools/pdf/PhysLabTools-manuale-ita.pdf). Si aggiorna a ogni modifica.

## Installazione

Serve Python 3.9 o successivo. I due pacchetti sono su PyPI:

```bash
pip install physanalysis physcanvas
pip install --upgrade physanalysis physcanvas    # per passare all'ultima versione
```

Da una copia locale del repository:

```bash
pip install ./physanalysis ./physcanvas
```

> Non usare `pip install physlab` o `physplot`, i vecchi nomi: su PyPI appartengono ad altri autori.

Alcune funzioni richiedono dipendenze facoltative, che si aggiungono tra parentesi quadre, per esempio `pip install "physanalysis[root]"`.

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
