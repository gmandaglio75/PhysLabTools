# Manuale 4: funzioni e simulazioni

[Indice](README.md) · Capitolo precedente: [Misure con errori](manuale-3-misure.md) · Capitolo successivo: [Fit di istogrammi](manuale-5-fit-istogrammi.md)

Prima di analizzare dati veri conviene saperli **simulare**: si conosce la risposta giusta e si può controllare che l'analisi la ritrovi. In questo capitolo costruiamo il modello di uno spettro di massa invariante, un picco su un fondo che decresce, e generiamo dei dati finti. Nel [capitolo 5](manuale-5-fit-istogrammi.md) li fitteremo.

## Una funzione pronta

`gaus`, `expo`, `pol1`… creano una `Function1D`: una funzione di x con dei parametri, definita in un intervallo, come `TF1` di ROOT.

```python
import numpy as np
from physanalysis import Function1D, Histogram1D, expo, gaus

picco = gaus(2.6, 3.6, [100, 3.097, 0.04])       # tra 2,6 e 3,6 GeV: altezza, media, sigma
print(picco.parameter_names)
print(picco.Eval(3.097), picco.Eval([3.0, 3.1]))
print(f"area = {picco.Integral():.3f}")
```

```text
['Constant', 'Mean', 'Sigma']
100.0 [ 5.28492108 99.71914514]
area = 10.027
```

- **`Eval(x)`** accetta un numero o un array, come tutte le funzioni di NumPy. Si può anche chiamare direttamente: `picco(3.097)`.
- **`Integral(a, b)`** integra tra a e b; senza limiti, su tutto l'intervallo. Per una gaussiana l'area è Constant · σ · √(2π).
- Le formule delle funzioni pronte sono nella pagina [Funzioni](funzioni.md#funzioni-pronte).

I parametri si leggono e si cambiano per nome o per posizione:

```python
picco.SetParameter("Sigma", 0.05)
picco.GetParameter("Sigma"), picco.parameters
```

## Una funzione tua

Qualsiasi funzione Python della forma `f(x, parametro1, parametro2, ...)` diventa una `Function1D`:

```python
def esponenziale(m, N, k):
    return N * np.exp(-k * (m - 2.6))

fondo = Function1D(esponenziale, 2.6, 3.6, [30, 1.5], parameter_names=["N", "k"])
fondo.Eval(2.6), fondo.Eval(3.6)
```

Senza `parameter_names` i nomi sono quelli della funzione Python: qui `N` e `k`.

## Somme di funzioni

Le funzioni pronte si sommano. Il risultato ha tutti i parametri, in fila da sinistra a destra:

```python
modello = (gaus + expo)(2.6, 3.6, [100, 3.097, 0.04, 8, -1.5])
print(modello.parameter_names)
segnale = modello.component("gaus")
fondo = modello.component("expo")
print(f"aree: segnale {segnale.Integral():.2f}, fondo {fondo.Integral():.2f}")
```

```text
['gaus_Constant', 'gaus_Mean', 'gaus_Sigma', 'expo_Constant', 'expo_Slope']
aree: segnale 10.03, fondo 31.25
```

Il segnale è circa un quarto del totale. Poiché `gaus` ed `expo` hanno entrambe un parametro `Constant`, i nomi prendono come prefisso quello della funzione. `component` estrae un termine della somma, con i suoi parametri.

```python
from physcanvas import Canvas, Function

with Canvas() as c:
    c.draw(Function(modello, 2.6, 3.6, label="totale").color("black"))
    c.draw(Function(segnale, 2.6, 3.6, label="segnale").color("red").line_style("--"))
    c.draw(Function(fondo, 2.6, 3.6, label="fondo").color("blue").line_style(":"))
    c.x_title("Massa [GeV]")
    c.legend()
```

![Il modello e le sue componenti](img/manual-4-model.png)

`Function` di `physcanvas` disegna qualsiasi funzione di x: una `Function1D` o una funzione Python.

## Simulare un esperimento

`GetRandom` estrae numeri distribuiti come la funzione, che fa da densità di probabilità: conta solo la sua forma, non la normalizzazione.

```python
rng = np.random.default_rng(3)
masse = modello.GetRandom(2000, rng=rng)
h = Histogram1D(masse, bins=50, range=(2.6, 3.6))
print(h)
```

```text
Histogram1D(n_bins=50, entries=2000, sumw=2000.0, underflow=0.0, overflow=0.0)
```

Per confrontare dati e modello bisogna passare dalla densità agli **eventi attesi in ogni bin**: N · f(x) · (larghezza del bin) / (area di f).

```python
from physcanvas import HistPlot

larghezza = h.widths[0]
area = modello.Integral()

def attesi(x):
    return 2000 * modello(x) * larghezza / area

with Canvas() as c:
    c.draw(HistPlot(h, label="dati simulati").color("black"), option="E")
    c.draw(Function(attesi, 2.6, 3.6, label="modello").color("red"))
    c.x_title("Massa [GeV]")
    c.y_title("Eventi / 20 MeV")
    c.legend()
```

![Dati simulati e modello](img/manual-4-simulated.png)

Lo stesso si fa in un passo, come in ROOT, con `FillRandom`:

```python
h2 = Histogram1D(bins=50, range=(2.6, 3.6))
h2.FillRandom(modello, 2000, rng=rng)
h2.entries
```

## Ripetere l'esperimento

Ripetendo la simulazione con le stesse condizioni, i dati cambiano: sono le **fluttuazioni statistiche** che un esperimento vero non può evitare.

```python
with Canvas(width=900, height=600) as c:
    c.Divide(2, 2)
    for i in range(4):
        c.cd(i + 1)
        prova = Histogram1D(modello.GetRandom(2000, rng=rng), bins=50, range=(2.6, 3.6))
        c.draw(HistPlot(prova).color("black"), option="E")
        c.draw(Function(attesi, 2.6, 3.6).color("red"))
        c.title(f"esperimento {i + 1}")
```

![Quattro esperimenti simulati](img/manual-4-toys.png)

Ripetere molte volte un esperimento simulato, i *toy Monte Carlo*, è il modo più sicuro per sapere se un'analisi dà risultati corretti. Lo faremo nel [capitolo 6](manuale-6-statistica.md).

## Una densità qualsiasi

Per estrarre molti numeri da una densità scritta come funzione Python c'è la classe `GetRandom`: calcola la distribuzione cumulativa una sola volta. Per esempio, l'angolo di un decadimento con distribuzione 1 + cos²θ:

```python
from physanalysis import GetRandom

angolo = GetRandom(lambda c: 1 + c**2, xmin=-1, xmax=1, rng=5)
coseni = angolo.sample(10000)
print(f"P(cos θ < -0,5) = {angolo.cdf(-0.5):.3f}")                 # 0,25 se fosse uniforme
print(f"frazione nei campioni = {np.mean(coseni < -0.5):.3f}")
```

```text
P(cos θ < -0,5) = 0.297
frazione nei campioni = 0.297
```

`inverse_cdf(p)` dà il valore sotto cui cade la frazione p dei numeri. La densità non deve essere normalizzata, ma non può essere negativa. Per due variabili c'è `GetRandom2D`.

## Riepilogo

| Per | Codice |
|---|---|
| una funzione pronta | `gaus(xmin, xmax, [parametri])`, `expo`, `pol1`, `breit_wigner`… |
| una funzione tua | `Function1D(f, xmin, xmax, [parametri])` |
| valori e integrali | `f.Eval(x)`, `f(x)`, `f.Integral(a, b)` |
| parametri | `SetParameter`, `GetParameter`, `parameter_names` |
| somme | `(gaus + expo)(xmin, xmax, [...])`, `component("gaus")` |
| numeri casuali | `f.GetRandom(n, rng=)`, `h.FillRandom(f, n)`, `GetRandom(densità, a, b)` |
| disegnare una funzione | `Function(f, xmin, xmax)` su una canvas, o `f.Draw()` |

Tutti i dettagli sono nella pagina [Funzioni e numeri casuali](funzioni.md). Prossimo capitolo: [Fit di istogrammi](manuale-5-fit-istogrammi.md).
