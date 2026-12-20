# Istogrammi

[Indice](README.md)

## `Histogram1D`

### Creare e riempire

```python
import numpy as np
from physanalysis import Histogram1D

rng = np.random.default_rng(0)
dati = rng.exponential(2.0, 5000)

h = Histogram1D(dati, bins=50, range=(0, 10))             # dai dati
h_bin = Histogram1D(dati, bins=[0, 1, 2, 5, 10])          # bin di larghezza diversa
h_pesi = Histogram1D(dati, bins=50, range=(0, 10), weights=np.full(5000, 0.1))
h_conteggi = Histogram1D(counts=[4, 9, 2], edges=[0, 1, 2, 3])   # errori = √n
h_vuoto = Histogram1D(bins=50, range=(0, 10))
h_vuoto.fill(dati)                                        # anche più volte
```

Con `counts` si possono indicare anche `errors` oppure `sumw2` (il quadrato degli errori), ed `entries`.

### Proprietà

| Proprietà | Significato |
|---|---|
| `counts`, `errors`, `sumw2` | contenuto, errore e somma dei pesi al quadrato di ogni bin |
| `edges`, `centers`, `widths`, `n_bins` | bordi, centri, larghezze e numero dei bin |
| `entries`, `total_entries` | eventi nei bin; compresi quelli fuori intervallo |
| `sumw`, `sumw2_total` | somme su tutti i bin |
| `mean`, `std` | media e deviazione standard, calcolate dai centri dei bin |
| `underflow`, `overflow` | contenuto sotto e sopra l'intervallo |
| `underflow_error`, `overflow_error` | i loro errori |
| `underflow_entries`, `overflow_entries`, `underflow_sumw2`, `overflow_sumw2` | eventi e pesi al quadrato fuori intervallo |

### Metodi in stile ROOT

```python
from physanalysis import expo, gaus

fit = h.Fit(expo)                        # vedi la pagina sui fit
ax = h.Draw("E", label="dati")           # dati e ultimo fit
h.Integral(1, 3)                         # contenuto tra x = 1 e x = 3
h.Interpolate(2.2)                       # interpolazione tra i centri
h.GetCumulative(normalize=True)          # nuovo istogramma, arriva a 1
h.GetRandom(100, rng=rng)                # numeri distribuiti come h

simulato = Histogram1D(bins=50, range=(0, 10))
simulato.FillRandom(gaus(0, 10, [1, 5, 0.5]), 1000, rng=rng)   # come in ROOT
simulato.FillRandom(h, 500, rng=rng)     # anche da un altro istogramma
```

| Metodo | Note |
|---|---|
| `Fit(function, xmin, xmax, p0=, method=)` | vedi [Fit](fit.md#fit-di-un-istogramma) |
| `Draw(option, ax=, color=, label=, fit=)` | opzioni combinabili: `"HIST"` contorno, `"F"` pieno, `"E"` punti con errori, `"same"` sul grafico corrente. Restituisce gli assi di Matplotlib. Richiede `physcanvas`. Nel terminale, per vederlo subito: [`set_interactive`](grafici.md#vedere-le-figure-nel-terminale) |
| `Integral(xmin, xmax, width=)` | i limiti sono valori di x. Un bin tagliato conta in proporzione |
| `Interpolate(x)` | lineare; costante oltre il primo e l'ultimo centro |
| `GetCumulative(forward=, normalize=)` | somma progressiva, da sinistra o da destra |
| `GetRandom(size, rng=)` | uniforme dentro ogni bin; senza `size` restituisce un solo numero |
| `FillRandom(sorgente, n, rng=)` | aggiunge `n` numeri distribuiti come una funzione o un istogramma. Da una funzione, solo dentro l'intervallo dell'istogramma |

`Draw` mostra la curva dell'ultimo `Fit` finché l'istogramma non cambia; `fit=False` la nasconde. Disegna sulla [canvas attiva](grafici.md#la-canvas-attiva), se c'è, altrimenti in una figura nuova.

### Operazioni

```python
a = Histogram1D(rng.normal(5, 1, 2000), bins=20, range=(0, 10))
b = Histogram1D(rng.normal(5, 2, 2000), bins=20, range=(0, 10))

somma, differenza = a + b, a - b
rapporto = a / b                         # uguale a a.ratio(b)
a.scale(0.5)                             # moltiplica contenuti ed errori
a.normalize()                            # somma dei contenuti = 1
a.density()                              # area = 1
a.rebin(4)                               # unisce i bin a gruppi di 4
a.slice(2, 8)                            # bin con il centro tra 2 e 8
a.integral(include_flow=True)            # somma di tutti i bin
minimo, massimo = a.poisson_interval()   # intervallo di Poisson per ogni bin
copia = a.copy()
```

- Le operazioni restituiscono un **nuovo** istogramma. `scale`, `normalize`, `density` e `rebin` accettano `inplace=True` per modificare l'originale.
- I due istogrammi devono avere gli stessi bin.
- `ratio(altro, error="binomial")` si usa quando il primo è un sottoinsieme del secondo. Per le efficienze è preferibile `Efficiency`, più sotto.
- Dove il denominatore è zero, il rapporto vale NaN.

`HistogramOperations(conteggi1, conteggi2)` offre `sum()`, `difference()` e `ratio()` su semplici array di conteggi; ogni metodo restituisce valori ed errori.

```python
from physanalysis import HistogramOperations

valori, errori = HistogramOperations([10, 20], [5, 10]).ratio()
```

## `Histogram2D`

```python
from physanalysis import Histogram2D

x, y = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
h2 = Histogram2D(x, y, bins=(40, 40), range=((-4, 4), (-4, 4)))
h2.fill([0.1], [0.2])

hx = h2.project_x()                      # Histogram1D, sommato su y
hy = h2.slice_x(-1, 1)                   # proiezione su y per x tra -1 e 1
h2.rebin(x_factor=2, y_factor=4)
h2.integral(area=True)                   # contenuto moltiplicato per l'area dei bin
```

| Gruppo | Nomi |
|---|---|
| Contenuto | `counts` (indici `[x, y]`), `errors`, `sumw2`, `entries`, `sumw`, `sumw2_total`, `shape` |
| Assi | `xedges`, `yedges`, `xcenters`, `ycenters`, `xwidths`, `ywidths`, `bin_areas` |
| Proiezioni | `project_x()`, `project_y()`, `slice_x(a, b)` (su y), `slice_y(a, b)` (su x) |
| Operazioni | `+`, `scale`, `normalize`, `density`, `rebin`, `integral`, `copy`, `save`, `load` |

`Histogram2D` non conserva gli eventi fuori intervallo.

## `Efficiency`

Frazione di eventi che supera una selezione, con errori asimmetrici corretti anche vicino a 0 e a 1.

```python
from physanalysis import Efficiency

totale = Histogram1D(rng.uniform(0, 100, 2000), bins=10, range=(0, 100))
passati = Histogram1D(counts=rng.binomial(totale.counts.astype(int), 0.8), edges=totale.edges)

eff = Efficiency(passati, totale, method="wilson")       # o passati.efficiency(totale)
eff.values, eff.lower, eff.upper
eff.errors_lo, eff.errors_hi                             # distanze dal valore
```

- `method` può essere `"wilson"`, `"clopper-pearson"` (prudente) o `"jeffreys"`.
- Altre proprietà: `passed`, `total`, `edges`, `centers`, `widths`, `n_bins`.
- Accetta anche semplici array di conteggi; in quel caso `edges` e `centers` non sono disponibili.
- I bin senza eventi valgono NaN.

### Il fit di un'efficienza

```python
from physanalysis import pol0

fit = eff.Fit(pol0)                      # efficienza costante; sigmoid per una soglia
fit.parameters, fit.errors, fit.at_limit
```

Usa la verosimiglianza binomiale, come `TEfficiency::Fit` in ROOT: non servono gli errori dei punti, e i bin con efficienza 0 o 1 valgono come gli altri. La funzione dà l'efficienza ed è mediata su ogni bin; può essere una funzione pronta, una `Function1D` o una funzione Python con `p0`. Per una curva di accensione c'è `sigmoid`, che stima da sola i valori iniziali. Con `sigmoid` il plateau resta tra 0 e 1; un parametro che si ferma su un suo limite viene fissato lì, con un avviso, ed elencato in `at_limit`. Il risultato è un `EfficiencyFit`, con tutto ciò che ha `Fit` più `function`, `efficiency` e `range`. Serve un'efficienza fatta da due istogrammi. Il [capitolo 6 del manuale](manuale-6-statistica.md) ne mostra un esempio.
