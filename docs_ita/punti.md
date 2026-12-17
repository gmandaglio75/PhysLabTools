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
| `Draw(opzione, ax=, color=, label=, fit=)` | `"P"` punti (predefinita), `"L"` linea, `"same"` sul grafico corrente. Richiede `physcanvas`. Nel terminale, per vederlo subito: [`set_interactive`](grafici.md#vedere-le-figure-nel-terminale) |
| `Eval(x)`, `Interpolate(x)` | lineare; oltre gli estremi prosegue con la pendenza dell'ultimo tratto, come in ROOT |
| `Integral(xmin, xmax)` | area tra la spezzata e l'asse x; oltre i punti non conta nulla |
| `GetRandom(size, rng=)` | numeri casuali con la spezzata come densità |
| `from_file(file, columns=, delimiter=, decimal=, skiprows=)` | legge i punti da un file di testo, vedi sotto |
| `copy()` | copia indipendente |

Proprietà: `x`, `y`, `xerr`, `yerr`, `n_points`, e per gli [errori asimmetrici](#errori-asimmetrici) `yerr_low`, `yerr_high`, `xerr_low`, `xerr_high`. I punti possono essere in qualsiasi ordine. Se più punti hanno la stessa x, `Eval`, `Integral` e `GetRandom` usano la media delle y.

## Leggere i punti da un file

Come `TGraphErrors("misure.txt")` in ROOT, `Graph1D.from_file` legge un file di testo a colonne:

```python
from pathlib import Path

Path("misure.txt").write_text("""\
# x    y     ey
1.0   2.1   0.2
2.0   3.9   0.2
3.0   6.2   0.3
""")

g = Graph1D.from_file("misure.txt")
```

| Colonne | Lette come |
|---|---|
| 2 | `x y` |
| 3 | `x y ey` |
| 4 | `x y ex ey`, come in ROOT |
| 6 | `x y exl exh eyl eyh`, come `TGraphAsymmErrors` |

- **Commenti e righe vuote** sono ignorati: le righe che cominciano con `#` e quelle vuote.
- **Altre colonne**: scegli quelle da usare con `columns=`, contando da 0 e nell'ordine della tabella. Per esempio `columns=(0, 2, 3)` per x, y ed ey.
- **CSV**: `delimiter=","`. Con una riga di intestazione senza `#` aggiungi `skiprows=1`.
- **Excel in italiano** salva i CSV con `;` tra le colonne e la virgola decimale (`2,1`): usa `Graph1D.from_file("misure.csv", delimiter=";", decimal=",", skiprows=1)`. Le codifiche di Excel sono riconosciute da sole.

## Errori asimmetrici

Come `TGraphAsymmErrors` di ROOT, ogni punto può avere un errore diverso sotto e sopra, o a sinistra e a destra:

```python
asimmetrico = Graph1D(
    [1, 2, 3, 4], [2.0, 4.1, 5.9, 8.2],
    yerr_low=0.2, yerr_high=[0.5, 0.6, 0.4, 0.7],   # un numero, oppure un valore per punto
)
asimmetrico.yerr_low, asimmetrico.yerr_high          # errori sotto e sopra
fit = asimmetrico.Fit(pol1)
asimmetrico.Draw()
```

- **Nel fit** ogni punto usa, come in ROOT, l'errore dal lato in cui passa la curva: quello superiore se la curva passa sopra il punto. Il fit si ripete finché queste scelte non cambiano più, e il resoconto lo segnala.
- **Con errori asimmetrici su x** (`xerr_low`, `xerr_high`) il fit usa ODR, scegliendo per ogni punto l'errore dal lato verso cui si trova la curva.
- **Entrambi i lati** devono essere positivi per il fit. Un errore nullo da un lato, per esempio un'efficienza uguale a 1, si disegna ma non si può usare nel fit: per le efficienze c'è [`Efficiency`](istogrammi.md#efficiency).
- `yerr` contiene due righe, basso e alto: è la forma che usa Matplotlib, ed è accettata anche da `Graph1D(x, y, yerr=...)`.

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
