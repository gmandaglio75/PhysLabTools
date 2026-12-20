# Picchi

[Indice](README.md)

Negli spettri di un rivelatore (gamma, alfa, di massa) i picchi stanno sopra un fondo che varia lentamente. `physanalysis` fa tre passi, come `TSpectrum` di ROOT:

| Passo | Metodo | In ROOT |
|---|---|---|
| stimare il fondo sotto i picchi | `h.background()` | `TSpectrum::Background` |
| trovare i picchi | `h.find_peaks(sigma)` | `TSpectrum::Search` |
| fittarli tutti insieme, con il fondo | `picchi.Fit()` o `PeakFit` | `TSpectrumFit` |

Tutti richiedono bin di larghezza uguale. Il [quinto notebook](../notebooks_ita/05_spettro_gamma.ipynb) li usa su uno spettro gamma completo, fino alla calibrazione e al riconoscimento di una sorgente.

## Un esempio: uno spettro gamma

Un fondo che scende, la riga del ¹³⁷Cs a 662 keV e le due del ⁶⁰Co a 1173 e 1332 keV. La risoluzione del rivelatore peggiora con l'energia:

```python
import numpy as np
from physanalysis import Histogram1D

rng = np.random.default_rng(1)
risoluzione = lambda E: np.sqrt(1.0 + 0.004 * E)                # sigma in keV
fondo = rng.exponential(400, 60000)
righe = [(662, 8000), (1173, 3000), (1332, 3000)]                # Cs-137 e Co-60
energie = np.concatenate([fondo] + [rng.normal(E, risoluzione(E), n) for E, n in righe])
h = Histogram1D(energie, bins=750, range=(0, 1500))              # bin da 2 keV

picchi = h.find_peaks(sigma=2.5)            # larghezza attesa, in keV
print(picchi.report())                      # posizioni, altezze, significatività
fit = picchi.Fit("expo", widths="sqrt")     # tre gaussiane più un fondo esponenziale
print(fit.areas, fit.area_errors)           # eventi in ogni picco: circa 8000, 3000, 3000
```

## Il fondo

```python
fondo_stimato = h.background(iterations=20)     # un nuovo Histogram1D
netto = h - fondo_stimato                       # solo i picchi
```

- **Algoritmo.** È SNIP: ogni bin viene sostituito dalla media dei vicini a distanza p, se è più bassa, per p da 1 a `iterations`. I picchi più stretti della finestra spariscono, il fondo resta.
- **`iterations`.** Deve superare la larghezza dei picchi in bin, circa 4 sigma. Con valori troppo grandi il fondo smette di seguire le curve dello spettro.
- **`smoothing`.** Prima di SNIP lo spettro viene smussato con una gaussiana larga `smoothing` bin, di default `iterations / 4`. **Senza smussare**, come fa ROOT, il fondo segue il bordo inferiore delle fluttuazioni e risulta sistematicamente basso. Con `smoothing=0` si ottiene l'algoritmo originale.

La funzione `snip(conteggi, iterations)` fa lo stesso calcolo su un array.

## La ricerca

```python
picchi = h.find_peaks(sigma=2.5, threshold=4, xmin=500)
picchi.positions                   # posizioni, da sinistra a destra
picchi.heights                     # altezze sopra il fondo, in conteggi per bin
picchi.significances               # quante deviazioni standard sopra le fluttuazioni
picchi.background                  # il fondo stimato con SNIP
```

Il risultato è un `PeakSearch`; `picchi.n_peaks`, o `len(picchi)`, è il numero di picchi trovati.

- **Il filtro.** Lo spettro viene confrontato con una gaussiana larga `sigma`, a cui si sottrae la media su ±6 sigma: risponde ai picchi di quella larghezza e non a un fondo costante o lineare, nemmeno ai bordi dello spettro.
- **La soglia è statistica.** La varianza dell'uscita del filtro si calcola dai conteggi, e un picco è accettato se supera `threshold` deviazioni standard. In ROOT la soglia è invece una frazione del picco più alto: un picco piccolo ma significativo accanto a uno grande va perso.
- **`threshold`.** Con 4 (il default) su uno spettro di 1000 bin di solo fondo si trova un picco falso ogni cento spettri circa; con 3, uno ogni due. La significatività è *locale*: più bin si guardano, più fluttuazioni superano la soglia per caso.
- **`sigma`.** È la larghezza attesa, nelle unità di x. Picchi più stretti di mezzo bin non si possono trovare.
- **Picchi vicini.** Due picchi distanti meno di 3-4 sigma possono essere visti come uno solo. Il fit li separa, se gli si danno le due posizioni. Massimi più vicini di 2 sigma contano sempre come un picco solo, il più significativo: due gaussiane uguali così vicine hanno un unico massimo, e i massimi in più vengono dalle fluttuazioni su una struttura larga.
- **Bordi.** A meno di 2 sigma dagli estremi dell'istogramma non si cercano picchi: metà del picco starebbe fuori.

## Il fit

```python
from physanalysis import PeakFit

fit = picchi.Fit("pol1")                                 # dalle posizioni trovate
fit = PeakFit(h, [1173, 1332], 2.5, xmin=1100, xmax=1400).run()   # posizioni date a mano

fit.areas, fit.area_errors             # eventi in ogni picco
fit.positions, fit.position_errors     # medie
fit.sigmas, fit.sigma_errors           # larghezze
fit.peak(0)                            # il primo picco da solo, come Function1D
fit.background_function()              # il fondo da solo
print(fit.report())                    # parametri, correlazioni e tabella dei picchi
```

- **Il modello.** È una somma di gaussiane, ciascuna descritta dal suo numero di eventi `N1`, `N2`…, dalla media `Mean1`… e dalla larghezza, più un fondo. Il fit dà quindi direttamente gli eventi di ogni picco, con errori e correlazioni.
- **Il metodo.** Come `h.Fit`, usa la verosimiglianza di Poisson per gli istogrammi non pesati.
- **Il fondo.** `"pol0"`, `"pol1"` (default), `"pol2"`, `"pol3"`, `"expo"`, una funzione pronta come `pol2`, oppure `None`. È funzione di x misurato dal centro dell'intervallo del fit: lontano da x = 0 i parametri di un polinomio sarebbero quasi equivalenti, e i loro errori difficili da calcolare.
- **I valori iniziali** vengono dalla ricerca, o dalle posizioni date e da SNIP.
- **Le larghezze.**

| `widths` | Larghezza | Quando |
|---|---|---|
| `"common"` (default) | una sola per tutti i picchi | una parte ristretta dello spettro |
| `"sqrt"` | sigma² = Sigma0² + K · media | uno spettro ampio: rumore dell'elettronica più statistica della carica |
| `"free"` | una per picco | picchi ben separati |

Con picchi sovrapposti e larghezze libere i dati raramente bastano a fissare due larghezze: il fit allarga un picco e restringe l'altro, e gli errori non coprono più i valori veri. I test lo verificano con toy Monte Carlo: con `"common"` e `"sqrt"` gli eventi trovati si distribuiscono attorno ai veri come dicono i loro errori.

## Disegnare

```python
from physcanvas import Canvas, VLine

with Canvas() as c:
    h.Draw("E", label="dati")                           # con il fit dei picchi
    picchi.background.Draw("same", label="fondo SNIP")
    for x in picchi.positions:
        c.draw(VLine(x).line_style(":"))
    c.x_range(1100, 1400)
    c.legend()
```
