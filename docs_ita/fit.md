# Fit

[Indice](README.md)

## Quale usare

| Dati | Strumento |
|---|---|
| un istogramma | `h.Fit(...)` |
| punti (x, y) con errori | `Graph1D(x, y, yerr=...).Fit(...)`: vedi [Punti sperimentali](punti.md) |
| punti, con controllo completo delle opzioni | `Fit(..., yerr=...)`, anche con `method="odr"` |
| singole misure, senza istogramma | `UnbinnedFit` |
| un'efficienza | `eff.Fit(...)`, con la verosimiglianza binomiale: vedi [Istogrammi](istogrammi.md) |

Con **pochi eventi per bin** il chi quadro dà risultati distorti: serve la verosimiglianza di Poisson, già predefinita in `h.Fit`. Il [primo notebook](../notebooks_ita/01_vita_media_muone.ipynb) spiega perché.

## Fit di un istogramma

```python
import numpy as np
from physanalysis import Histogram1D, gaus, pol1

rng = np.random.default_rng(1)
dati = np.concatenate([rng.normal(5, 0.3, 400), rng.uniform(0, 10, 1500)])
h = Histogram1D(dati, bins=50, range=(0, 10))

picco = h.Fit(gaus, 4.4, 5.6)                            # solo in un intervallo
fit = h.Fit(gaus + pol1, p0=[50, 5, 0.4, 30, 0])         # segnale e fondo
print(fit.report())
```

- **Funzione.** Può essere una funzione pronta, una `Function1D` o una funzione Python. Una `Function1D` viene aggiornata con i parametri trovati, e i suoi limiti e parametri fissi sono rispettati.
- **Valori iniziali.** Sono automatici per le funzioni pronte. Per somme e funzioni Python servono in `p0`.
- **Metodo.** `"auto"` usa Poisson per gli istogrammi non pesati e il chi quadro per quelli pesati. `"chi2"` forza il chi quadro ed esclude i bin con errore nullo, come fa ROOT.
- **Unità.** La funzione dà gli eventi attesi *in un bin*. È mediata su ogni bin, quindi anche i bin larghi sono trattati correttamente.

Il risultato è un `HistogramFit`: ha tutto ciò che ha `Fit`, più `function`, `histogram`, `range` e `n_excluded` (bin esclusi).

### Numero di eventi del segnale

È l'area del solo segnale divisa per la larghezza del bin:

```python
segnale = fit.function.component("gaus")
larghezza = h.widths[0]
eventi = segnale.Integral() / larghezza
errore = segnale.IntegralError() / larghezza
```

### Parametri fissi

```python
f = gaus(4, 6)
f.FixParameter("Sigma", 0.3)
h.Fit(f, 4, 6)
f.GetParameter("Mean"), f.GetParError("Mean")
```

## `Fit`: punti con errori

```python
from physanalysis import Fit

def retta(x, a, b):
    return a * x + b

x = np.linspace(0, 10, 15)
y = retta(x, 2, 1) + rng.normal(0, 0.5, 15)

fit = Fit(retta, x, y, yerr=np.full(15, 0.5), p0=[1, 0],
          parameter_names=["a", "b"]).run()
fit.parameters, fit.errors
```

Il fit parte con `.run()`, che restituisce l'oggetto stesso.

| Argomento | Significato |
|---|---|
| `yerr`, `xerr` | errori su y e su x; `xerr` è usato solo da `"odr"` |
| `p0` | valori iniziali, obbligatori per `"poisson"` e `"odr"` |
| `bounds` | `([minimi], [massimi])`, non usato da `"odr"` |
| `fixed` | nomi o posizioni dei parametri da tenere al valore di `p0` |
| `absolute_sigma` | `False` se gli errori sono solo relativi tra loro |
| `method` | vedi sotto |

| `method` | Uso |
|---|---|
| `"curve_fit"` o `"chi2"` | chi quadro con errori su y (predefinito) |
| `"poisson"` | conteggi; non accetta `yerr`, e i bin vuoti vanno inclusi |
| `"odr"` | errori su x e su y |

```python
con_errori_x = Fit(retta, x, y, xerr=np.full(15, 0.1), yerr=np.full(15, 0.5),
                   p0=[1, 0], method="odr").run()
pendenza = Fit(retta, x, y, yerr=np.full(15, 0.5), p0=[1, 1],
               parameter_names=["a", "b"], fixed=["b"]).run()
```

### Risultati

| Nome | Significato |
|---|---|
| `parameters`, `errors`, `covariance`, `correlation` | parametri e incertezze |
| `chi2`, `ndf`, `reduced_chi2`, `p_value` | qualità del fit |
| `residuals`, `pulls` | scarti, e scarti divisi per l'errore |
| `confidence_band(x, level=)` | `x`, curva, limite inferiore, limite superiore |
| `nll` | −ln L al minimo, solo per `"poisson"` |
| `statistics` | l'oggetto `FitStatistics` |
| `report()` | riassunto in testo |

```python
x_banda, curva, basso, alto = fit.confidence_band(np.linspace(0, 10, 100), level=0.95)
```

- Con `"poisson"` il chi quadro è quello di Pearson. Con meno di qualche evento atteso per bin, il p-value è solo indicativo.
- Se gli errori non si possono calcolare, per esempio perché un parametro è al limite, `errors` vale `None` e compare un avviso.

## `UnbinnedFit`: singole misure

Usa ogni valore senza dividerlo in bin: è la scelta più precisa con pochi dati.

```python
from physanalysis import UnbinnedFit

def forma(x, mu, sigma):                 # non serve normalizzarla
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)

misure = rng.normal(2.0, 0.5, 500)
fit = UnbinnedFit(forma, misure, p0=[1.8, 0.6], xmin=0, xmax=4,
                  bounds=[(None, None), (0.01, None)],
                  parameter_names=["mu", "sigma"]).run()
print(fit.report())
```

- `xmin` e `xmax` sono l'intervallo su cui normalizzare: i dati devono starci dentro.
- **`bounds` ha un formato diverso da `Fit`:** una coppia `(minimo, massimo)` per ogni parametro.
- `extended=True` aggiunge il numero atteso di eventi, che deve essere il primo parametro della funzione.
- Risultati: `parameters`, `errors`, `covariance`, `correlation`, `nll`, `report()`. Non c'è un chi quadro.

## Modelli composti

Per i fit di istogrammi basta `gaus + pol1`. Con `Fit`, le classi di `physanalysis.model` combinano funzioni Python qualsiasi:

```python
from physanalysis import CompositeModel, ScaledModel

segnale = ScaledModel(forma, name="segnale")             # aggiunge un'ampiezza
fondo = ScaledModel(lambda x, k: np.exp(-k * x), name="fondo")
totale = segnale + fondo                                 # un CompositeModel; anche - e *
totale.parameter_names, totale.n_params
totale.evaluate(x, 100, 5, 1, 50, 0.2)                   # o totale(x, ...)
```

I parametri sono in fila, da sinistra a destra. `2.0 * segnale` moltiplica per un numero fisso.

## `FitStatistics`

Calcola chi quadro, pull e bande per un fit fatto con altri strumenti, anche con **misure correlate**:

```python
from scipy.optimize import curve_fit
from physanalysis import FitStatistics

valori, covarianza = curve_fit(retta, x, y, sigma=np.full(15, 0.5), absolute_sigma=True)
stat = FitStatistics(x, y, retta, valori, data_errors=np.full(15, 0.5),
                     parameter_covariance=covarianza)
stat.summary()                           # chi2, reduced_chi2, p_value, ndf
```

| Nome | Significato |
|---|---|
| `data_covariance=` | al posto di `data_errors`, per misure correlate |
| `chi2()`, `reduced_chi2()`, `p_value()`, `ndf`, `n_points` | qualità del fit |
| `residuals`, `pulls(decorrelated=)`, `chi2_contributions()` | scarti e contributo di ogni punto |
| `parameter_errors`, `parameter_correlation` | incertezze dei parametri |
| `prediction_at(x)` | valori, covarianza ed errori in nuovi punti |
| `prediction_errors`, `confidence_band(x)` | incertezza della curva |
| `data_errors`, `covariance(mode)`, `combined_covariance`, `combined_errors` | errori dei dati, anche sommati a quelli della curva |
| `numerical_jacobian()`, `report()` | derivate rispetto ai parametri, riassunto |

Per un confronto con una previsione i cui errori sono indipendenti dai dati, si usa `mode="prediction"`.
