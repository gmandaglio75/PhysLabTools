# Manuale 1: primi passi

[Indice](README.md) · Capitolo successivo: [Grafici](manuale-2-grafici.md)

In questo capitolo misuriamo molte volte il periodo di un pendolo, raccogliamo le misure in un istogramma e ne ricaviamo valore medio e risoluzione con un fit. Sono i tre gesti su cui si basa tutto il resto: **riempire**, **disegnare**, **fittare**.

## Prima di cominciare

Installa i due pacchetti come spiegato nell'[indice](README.md#installazione). Gli esempi si possono copiare in un notebook Jupyter, una cella per blocco, oppure in uno script. In uno script, per vedere le figure, aggiungi alla fine:

```text
import matplotlib.pyplot as plt
plt.show()
```

Ogni capitolo è indipendente: il primo blocco importa tutto ciò che serve.

## Le misure

Non abbiamo un pendolo a portata di mano, quindi simuliamo le misure: 300 periodi presi con un cronometro a mano, con periodo vero di 2,006 s e una risoluzione di 0,05 s.

```python
import numpy as np
from physanalysis import Histogram1D, gaus

rng = np.random.default_rng(42)          # il seme rende ripetibili i numeri casuali
periodi = rng.normal(2.006, 0.05, 300)   # 300 misure in secondi
periodi[:5]
```

`rng` è il generatore di numeri casuali di NumPy. Con lo stesso seme (42) otterrai esattamente i numeri di questo manuale.

## Il primo istogramma

Un istogramma divide l'intervallo in *bin* e conta le misure che cadono in ognuno:

```python
h = Histogram1D(periodi, bins=20, range=(1.8, 2.2))
print(h)
print(h.entries, h.mean, h.std)
```

```text
Histogram1D(n_bins=20, entries=300, sumw=300.0, underflow=0.0, overflow=0.0)
300 2.0038 0.04670717289667612
```

- **`bins` e `range`** fissano 20 bin larghi 0,02 s tra 1,8 e 2,2 s.
- **`underflow` e `overflow`** contano le misure fuori intervallo: qui nessuna.
- **`mean` e `std`** sono calcolate dai centri dei bin, quindi sono vicine ma non identiche a `periodi.mean()` e `periodi.std()`.

Il contenuto dei bin e i loro errori sono array NumPy:

```python
h.counts[8:12], h.errors[8:12], h.centers[8:12]
```

L'errore di un bin con n conteggi è √n, come in ROOT.

## Disegnarlo

```python
ax = h.Draw("E", label="misure")         # "E": punti con barre d'errore
ax.set_xlabel("Periodo [s]")
ax.set_ylabel("Misure / 0,02 s")
ax.legend()
```

![Istogramma dei periodi](img/manual-1-histogram.png)

`Draw` restituisce gli *assi* di Matplotlib: con `ax` puoi usare qualsiasi comando di Matplotlib. Le altre opzioni sono `"HIST"` per il contorno e `"F"` per l'istogramma pieno. Nel [capitolo 2](manuale-2-grafici.md) vedremo come curare i grafici con `physcanvas`.

## Il fit

Ci aspettiamo che le misure seguano una gaussiana. Il fit trova i parametri che la descrivono meglio:

```python
fit = h.Fit(gaus)
print(fit.report())
```

```text
Fit of gaus from 1.8 to 2.2 (20 bins)
Method: Poisson likelihood (min -ln L = 5.27322)

Fit statistics
------------------------------------------------
Mode                 : fit
Data points          : 20
Free parameters      : 3
Degrees of freedom   : 17
Chi-square           : 13.4592
Reduced chi-square   : 0.791719
p-value              : 0.704942

Parameters
------------------------------------------------
Constant             = 51.6356 +/- 3.67161
Mean                 = 2.0038 +/- 0.00269757
Sigma                = 0.0463574 +/- 0.00192481

Parameter correlation matrix
------------------------------------------------
[[ 1.000000e+00 -1.471701e-04 -5.837290e-01]
 [-1.471701e-04  1.000000e+00  2.886983e-04]
 [-5.837290e-01  2.886983e-04  1.000000e+00]]
```

Come si legge:

- **Method.** Un istogramma di conteggi si fitta con la verosimiglianza di Poisson, la scelta corretta anche con pochi eventi per bin. È automatica: lo vedremo meglio nel [capitolo 5](manuale-5-fit-istogrammi.md).
- **Parametri.** `Mean` è il periodo, `Sigma` la risoluzione del cronometro, `Constant` l'altezza del picco. Il valore vero (2,006 s) dista dalla stima meno di un errore.
- **Chi-square e p-value** dicono se la gaussiana è adatta. Un p-value molto piccolo, sotto 0,01, segnalerebbe un problema.

I numeri si leggono anche uno per uno:

```python
fit.parameters                           # array: Constant, Mean, Sigma
fit.errors
periodo = fit.function.GetParameter("Mean")
errore = fit.function.GetParError("Mean")
print(f"T = {periodo:.4f} ± {errore:.4f} s")
```

```text
T = 2.0038 ± 0.0027 s
```

L'errore sulla media (0,0027 s) è molto più piccolo della risoluzione (0,05 s): è circa σ/√N, perché abbiamo 300 misure.

## Dati e fit insieme

Dopo un fit, `Draw` disegna anche la curva:

```python
ax = h.Draw("E", label="misure")
ax.set_xlabel("Periodo [s]")
ax.legend()
ax.figure.savefig("periodo.png")         # salva la figura
```

![Istogramma con il fit](img/manual-1-fit.png)

`ax.figure` è la figura di Matplotlib, che si salva in PNG, PDF o SVG secondo l'estensione.

## Riepilogo

| Gesto | Codice |
|---|---|
| riempire un istogramma | `Histogram1D(dati, bins=, range=)` |
| leggerne il contenuto | `counts`, `errors`, `centers`, `mean`, `std` |
| disegnarlo | `h.Draw("E")` |
| fittarlo | `fit = h.Fit(gaus)`, poi `fit.report()` |
| leggere un parametro | `fit.function.GetParameter("Mean")`, `GetParError` |

Tutti i dettagli sono nella pagina [Istogrammi](istogrammi.md). Prossimo capitolo: [Grafici](manuale-2-grafici.md).
