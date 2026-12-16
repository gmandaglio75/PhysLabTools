# Punti sperimentali

[Indice](README.md)

`Graph1D` contiene punti (x, y) con i loro errori, come `TGraphErrors` di ROOT.

```python
import numpy as np
from physanalysis import Graph1D, pol1

rng = np.random.default_rng(1)
x = np.linspace(0, 10, 12)
y = 2 * x + 1 + rng.normal(0, 0.5, 12)

g = Graph1D(x, y, yerr=0.5)              # un numero, oppure un valore per punto
fit = g.Fit(pol1)
print(fit.report())

ax = g.Draw(label="dati")                # punti con errori e ultimo fit
ax.set_xlabel("x")

g.Eval(2.5)                              # interpolazione tra i punti
g.Integral(1, 4)                         # area sotto la spezzata
```

| Metodo | Note |
|---|---|
| `Fit(funzione, xmin, xmax, p0=, method=)` | vedi sotto |
| `Draw(opzione, ax=, color=, label=, fit=)` | `"P"` punti (predefinita), `"L"` linea, `"same"` sul grafico corrente. Richiede `physcanvas` |
| `Eval(x)`, `Interpolate(x)` | lineare; oltre gli estremi prosegue con la pendenza dell'ultimo tratto, come in ROOT |
| `Integral(xmin, xmax)` | area tra la spezzata e l'asse x; oltre i punti non conta nulla |
| `GetRandom(size, rng=)` | numeri casuali con la spezzata come densità |
| `copy()` | copia indipendente |

Proprietà: `x`, `y`, `xerr`, `yerr`, `n_points`. I punti possono essere in qualsiasi ordine. Se più punti hanno la stessa x, `Eval`, `Integral` e `GetRandom` usano la media delle y.

## Fit

Funzioni, valori iniziali, parametri fissi e limiti sono come per gli [istogrammi](fit.md#fit-di-un-istogramma). Il risultato è un `GraphFit`: ha tutto ciò che ha [`Fit`](fit.md#risultati), più `function`, `graph` e `range`.

| Errori forniti | Metodo scelto da `"auto"` |
|---|---|
| solo `yerr` | chi quadro |
| `xerr` e `yerr` | ODR, che usa entrambi |
| nessuno | minimi quadrati, con l'errore stimato dalla dispersione dei punti |

```python
con_x = Graph1D(x, y, xerr=0.1, yerr=0.5)
fit = con_x.Fit(pol1)                    # errori su x e y
fit = con_x.Fit(pol1, method="chi2")     # ignora gli errori su x
fit = Graph1D(x, y).Fit(pol1, 2, 8)      # senza errori, solo tra 2 e 8
```

- **Senza errori** il chi quadro è uguale ai gradi di libertà per costruzione: non dice se la funzione è adatta.
- Con errori su x, i limiti dei parametri non sono applicati durante il fit. Se il risultato li supera, compare un errore.
- Serve almeno un punto in più dei parametri liberi.
- Se i punti sono **conteggi**, usa un istogramma: con pochi eventi il chi quadro dà risultati distorti.

## Numeri casuali da una curva

`GetRandom` è utile quando una distribuzione è nota solo per punti, per esempio uno spettro preso da una tabella. La spezzata non deve essere normalizzata, ma nessuna y può essere negativa.

```python
spettro = Graph1D([0, 1, 2, 4, 6], [0, 3, 5, 2, 0])
energie = spettro.GetRandom(1000, rng=rng)
```

Per punti misurati con errori grandi il campione riproduce anche le fluttuazioni: meglio fare prima un fit e usare `fit.function.GetRandom(...)`.
