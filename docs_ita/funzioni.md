# Funzioni e numeri casuali

[Indice](README.md)

## `Function1D`

Una funzione di x con parametri, definita in un intervallo. È l'equivalente di `TF1` di ROOT.

```python
import numpy as np
from physanalysis import Function1D, gaus

f = gaus(0, 10, [100, 5, 0.5])                           # funzione pronta
g = Function1D(lambda t, N, tau: N * np.exp(-t / tau), 0, 10, [40, 2.2])

f.Eval(5)                                                # un numero, o un array
f.Integral(4.5, 5.5)                                     # senza limiti: tutto l'intervallo
f.GetCumulative(normalize=True).Eval(5)                  # circa 0.5
rng = np.random.default_rng(1)
dati = f.GetRandom(1000, rng=rng)
ax = f.Draw(color="red", label="gaussiana")
```

| Metodo | Note |
|---|---|
| `Eval(x)` | valore in x |
| `Integral(xmin, xmax)` | accetta anche limiti infiniti |
| `IntegralError(xmin, xmax)` | errore sull'integrale, dopo un fit |
| `GetCumulative(normalize=)` | nuova funzione, integrale da `xmin` a x |
| `GetRandom(size, xmin=, xmax=, rng=)` | la funzione non deve essere negativa |
| `Draw(option, ax=, color=, label=, n_points=)` | `"same"` la aggiunge al grafico corrente. Nel terminale, per vederla subito: [`set_interactive`](grafici.md#vedere-le-figure-nel-terminale) |
| `component(i)` | un termine di una somma, per posizione o per nome |
| `copy()` | copia indipendente |

### Parametri

```python
f = gaus(4, 6)                           # parametri ancora da assegnare
f.SetParameters(100, 5, 0.5)
f.SetParameter("Mean", 5.1)              # per nome o per posizione
f.GetParameter("Mean")
f.FixParameter("Sigma", 0.5)             # costante nei fit
f.SetParLimits("Mean", 4.5, 5.5)         # limiti nei fit
f.ReleaseParameter("Sigma")              # di nuovo libero, senza limiti
```

Dopo un fit sono disponibili anche `errors`, `covariance` e `GetParError(nome)`. Altre proprietà: `parameters`, `parameter_names`, `n_parameters`, `fixed`, `bounds`, `xmin`, `xmax`.

Cambiare i parametri cancella errori e covarianza, che non sarebbero più validi.

## Funzioni pronte

| Nome | Formula | Parametri |
|---|---|---|
| `gaus` | Constant · exp(−½ ((x − Mean)/Sigma)²) | `Constant`, `Mean`, `Sigma` |
| `expo` | exp(Constant + Slope · x) | `Constant`, `Slope` |
| `pol0`, `pol1`, `pol2`, `pol3` | p0 + p1·x + p2·x² + … | `p0`, `p1`, … |
| `expo_pol(2)`, `expo_pol(3)`… | exp(p0 + p1·x + p2·x² + …) | `p0`, `p1`, … |
| `pol(n)` | polinomio di grado n | `p0` … `pn` |
| `breit_wigner` | Constant / (1 + ((x − Mean)/(Gamma/2))²) | `Constant`, `Mean`, `Gamma` |
| `relativistic_breit_wigner` | Constant · (Mean·Gamma)² / ((x² − Mean²)² + (Mean·Gamma)²) | `Constant`, `Mean`, `Gamma` |
| `crystal_ball` | gaussiana con coda a potenza a sinistra | `Constant`, `Mean`, `Sigma`, `Alpha`, `N` |
| `sigmoid` | gradino da 0 a `Plateau`, a metà in `Threshold`; scende se `Width` è negativa | `Plateau`, `Threshold`, `Width` |

- Sono di tipo `FunctionType`: `gaus(0, 10)` crea una `Function1D`, mentre `h.Fit(gaus)` ne crea una nuova a ogni fit.
- `Constant` è l'**altezza** del picco, non l'area.
- Nei fit di istogrammi i valori iniziali sono stimati automaticamente.

### Somme

```python
from physanalysis import pol1

totale = (gaus + pol1)(0, 10, [50, 5, 0.4, 20, 1])
totale.parameter_names                   # ['Constant', 'Mean', 'Sigma', 'p0', 'p1']
picco = totale.component("gaus")
```

Se due termini hanno parametri con lo stesso nome, il nome della funzione viene aggiunto a tutti: in `gaus + expo` si hanno `gaus_Constant`, `gaus_Mean`, `gaus_Sigma`, `expo_Constant` ed `expo_Slope`. Se lo stesso termine compare due volte, usa la posizione: `component(0)`.

## `GetRandom`

Genera numeri da una qualsiasi densità, anche non normalizzata. È utile quando servono molti campioni dalla stessa forma, perché la cumulativa si calcola una volta sola.

```python
from physanalysis import GetRandom

gen = GetRandom(lambda x: x**2 * np.exp(-x), xmin=0, xmax=20, rng=42)
campione = gen.sample(1000)              # oppure gen(1000)
gen.cdf(3.0)                             # probabilità cumulativa
gen.inverse_cdf(0.5)                     # mediana
gen.normalization                        # integrale della funzione
```

`n_grid` (10001) è il numero di punti della griglia: aumentalo per funzioni con strutture molto strette.

## `GetRandom2D`

```python
from physanalysis import GetRandom2D

gen2 = GetRandom2D(lambda x, y: np.exp(-0.5 * (x**2 + y**2 - x * y)),
                   xmin=-4, xmax=4, ymin=-4, ymax=4, nx=201, ny=201, rng=0)
x, y = gen2.sample(1000)
```
