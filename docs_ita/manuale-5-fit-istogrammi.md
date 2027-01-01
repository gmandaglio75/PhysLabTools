# Manuale 5: fit di istogrammi

[Indice](README.md) · Capitolo precedente: [Funzioni e simulazioni](manuale-4-funzioni.md) · Capitolo successivo: [Statistica](manuale-6-statistica.md)

Riprendiamo lo spettro simulato nel [capitolo 4](manuale-4-funzioni.md): un picco a 3,097 GeV su un fondo esponenziale. Vogliamo misurare posizione e larghezza del picco e contare gli eventi di segnale. Poiché i dati sono simulati, conosciamo le risposte giuste: circa 486 eventi di segnale su 2000.

## I dati

```python
import numpy as np
from physanalysis import Histogram1D, expo, gaus

modello_vero = (gaus + expo)(2.6, 3.6, [100, 3.097, 0.04, 8, -1.5])
rng = np.random.default_rng(3)
h = Histogram1D(modello_vero.GetRandom(2000, rng=rng), bins=50, range=(2.6, 3.6))
```

## Valori iniziali, un pezzo alla volta

Un fit cerca il minimo partendo da dei **valori iniziali**. Per le funzioni pronte da sole li stima `physanalysis`; per una somma vanno dati. Un buon metodo è fittare prima i pezzi separatamente: il fondo in una zona senza picco, il picco in una finestra stretta.

```python
fit_fondo = h.Fit(expo, 3.3, 3.6)                # solo la banda laterale a destra
fit_picco = h.Fit(gaus, 3.0, 3.2)                # solo la zona del picco
print("fondo:", fit_fondo.parameters)
print("picco:", fit_picco.parameters)
```

```text
fondo: [ 9.90383752 -2.05632027]
picco: [1.15011495e+02 3.09471547e+00 5.62934672e-02]
```

Il primo argomento dopo la funzione è l'inizio dell'intervallo del fit, il secondo la fine. L'altezza del picco è sovrastimata, perché comprende il fondo sottostante; ma come punto di partenza basta.

## Il fit completo

```python
iniziali = [*fit_picco.parameters, *fit_fondo.parameters]
fit = h.Fit(gaus + expo, p0=iniziali)
print(fit.report())
```

```text
Fit of gaus+expo from 2.6 to 3.6 (50 bins)
Method: Poisson likelihood (min -ln L = 16.2307)

Fit statistics
------------------------------------------------
Mode                 : fit
Data points          : 50
Free parameters      : 5
Degrees of freedom   : 45
Chi-square           : 32.8014
Reduced chi-square   : 0.72892
p-value              : 0.911925

Parameters
------------------------------------------------
gaus_Constant        = 95.0015 +/- 6.72339
gaus_Mean            = 3.09768 +/- 0.00272139
gaus_Sigma           = 0.0400012 +/- 0.00254682
expo_Constant        = 8.18482 +/- 0.287231
expo_Slope           = -1.57054 +/- 0.0971008

Parameter correlation matrix
------------------------------------------------
[[ 1.        0.00172  -0.5702    0.020927 -0.02601 ]
 [ 0.00172   1.       -0.026074  0.057339 -0.055362]
 [-0.5702   -0.026074  1.        0.097524 -0.122229]
 [ 0.020927  0.057339  0.097524  1.       -0.994985]
 [-0.02601  -0.055362 -0.122229 -0.994985  1.      ]]
```

- **Media e sigma** del picco sono compatibili con i valori veri, 3,097 e 0,04 GeV.
- **Il p-value** dice che il modello descrive bene i dati.
- **Le correlazioni** mostrano quali parametri si influenzano: altezza e larghezza del picco sono anticorrelate (−0,57), e i due parametri del fondo lo sono quasi del tutto (−0,99), perché `expo_Constant` fissa il valore della funzione in x = 0, lontano dai dati: per restare sui dati, un cambiamento della pendenza va compensato da un cambiamento della costante.

Il metodo è la verosimiglianza di Poisson, scelto da solo perché l'istogramma contiene conteggi. Fra poco vedremo perché è importante.

## Quanti eventi di segnale

La funzione dà gli eventi attesi in un bin. Gli eventi di segnale sono quindi l'area della sola gaussiana divisa per la larghezza del bin:

```python
segnale = fit.function.component("gaus")
larghezza = h.widths[0]
eventi = segnale.Integral() / larghezza
errore = segnale.IntegralError() / larghezza
print(f"segnale: {eventi:.0f} ± {errore:.0f} eventi")
```

```text
segnale: 476 ± 30 eventi
```

`IntegralError` propaga gli errori dei parametri, comprese le correlazioni. Il valore vero, 486, è compatibile entro un errore.

## Il grafico finale

Dati, fit totale, componenti, banda di confidenza e pull sotto:

```python
from physcanvas import CanvasSplit, ConfidenceBand, Function, GraphErrors, HistPlot, HLine

fondo = fit.function.component("expo")
with CanvasSplit(ratio=0.3) as (sopra, sotto):
    sopra.draw(ConfidenceBand.from_fit(fit).fill_color("red").fill_alpha(0.25))
    sopra.draw(HistPlot(h, label="dati").color("black"), option="E")
    sopra.draw(Function.from_fit(fit, label="segnale + fondo").color("red"))
    sopra.draw(Function(fondo, 2.6, 3.6, label="fondo").color("blue").line_style("--"))
    sopra.y_title("Eventi / 20 MeV")
    sopra.legend()
    sotto.draw(GraphErrors(h.centers, fit.pulls, yerr=1.0).color("black"))
    sotto.draw(HLine(0).color("red"))
    sotto.x_title("Massa [GeV]")
    sotto.y_title("Pull")
```

![Fit di segnale e fondo, con i pull](img/manual-5-fit.png)

Scriverlo a mano permette di scegliere ogni dettaglio. Per la figura usuale basta una riga, con `fit_figure` (da `physcanvas` 0.9.0):

```python
from physcanvas import fit_figure

nomi = {"data": "dati", "gaus": "segnale", "expo": "fondo"}
figura = fit_figure(fit, x_title="Massa [GeV]", y_title="Eventi / 20 MeV", labels=nomi)
```

![La stessa figura con fit_figure](img/manual-5-figure.png)

Le fasce grigie sono a 1σ e 2σ: in un buon fit circa due pull su tre stanno nella prima, e quasi tutti nella seconda. Le altre opzioni sono nella pagina [Grafici](grafici.md).

## Poisson o chi quadro?

Il chi quadro assume che ogni bin abbia un errore gaussiano √n. Con pochi conteggi non è vero: un bin con 0 eventi avrebbe errore 0, e infatti viene scartato. Le fluttuazioni verso il basso pesano più di quelle verso l'alto, e il fit ne esce **distorto**.

Verifichiamolo con la vita media del muone, 2,2 µs: ripetiamo 200 volte un esperimento con soli 100 decadimenti e fittiamo con i due metodi.

```python
vita_poisson, vita_chi2 = [], []
for _ in range(200):
    tempi = Histogram1D(rng.exponential(2.2, 100), bins=40, range=(0, 10))
    for metodo, risultati in (("poisson", vita_poisson), ("chi2", vita_chi2)):
        prova = tempi.Fit(expo, method=metodo)
        risultati.append(-1 / prova.function.GetParameter("Slope"))

print(f"Poisson:     τ = {np.mean(vita_poisson):.2f} µs, dispersione {np.std(vita_poisson):.2f}")
print(f"chi quadro:  τ = {np.mean(vita_chi2):.2f} µs, dispersione {np.std(vita_chi2):.2f}")
```

```text
Poisson:     τ = 2.22 µs, dispersione 0.25
chi quadro:  τ = 2.65 µs, dispersione 0.58
```

Con Poisson la media ritrova 2,2 µs; con il chi quadro è spostata di quasi il 20%, e anche la dispersione è peggiore. Per questo `h.Fit` usa Poisson ogni volta che l'istogramma contiene conteggi. Il chi quadro va bene per istogrammi pesati, o quando ogni bin ha molti eventi. Il [primo notebook](../notebooks_ita/01_vita_media_muone.ipynb) approfondisce l'argomento.

## Senza istogramma

Con pochi dati si può evitare del tutto di dividerli in bin: `UnbinnedFit` usa ogni misura singolarmente. La funzione è la forma della distribuzione; la normalizzazione nell'intervallo la calcola il fit.

```python
from physanalysis import UnbinnedFit

def decadimento(t, tau):
    return np.exp(-t / tau)

tempi = rng.exponential(2.2, 100)
fit_libero = UnbinnedFit(decadimento, tempi, p0=[2.0], xmin=0, xmax=30,
                         bounds=[(0.1, None)], parameter_names=["tau"]).run()
print(f"τ = {fit_libero.parameters[0]:.2f} ± {fit_libero.errors[0]:.2f} µs")
```

```text
τ = 2.30 ± 0.23 µs
```

`xmin` e `xmax` sono l'intervallo in cui la forma viene normalizzata: tutti i dati devono starci dentro. `UnbinnedFit` parte con `.run()`. Non ha un chi quadro, perché non ci sono bin con cui confrontare la funzione.

## Riepilogo

| Per | Codice |
|---|---|
| fit in un intervallo | `h.Fit(gaus, xmin, xmax)` |
| fit di una somma | `h.Fit(gaus + expo, p0=[...])` |
| eventi di segnale | `component("gaus").Integral() / larghezza`, e `IntegralError` |
| curve | `Function.from_fit(fit)`, `ConfidenceBand.from_fit(fit)` |
| metodo | Poisson, predefinito per i conteggi; `method="chi2"` per forzare il chi quadro |
| senza bin | `UnbinnedFit(f, dati, p0=, xmin=, xmax=).run()` |

Tutti i dettagli sono nella pagina [Fit](fit.md). Prossimo capitolo: [Statistica](manuale-6-statistica.md).
