# Manuale 3: misure con errori

[Indice](README.md) · Capitolo precedente: [Grafici](manuale-2-grafici.md) · Capitolo successivo: [Funzioni e simulazioni](manuale-4-funzioni.md)

Un'esperienza classica di laboratorio: misurare il periodo T di un pendolo per diverse lunghezze L e ricavare l'accelerazione di gravità g da

T² = (4π² / g) · L

I dati sono punti (L, T) con un errore su entrambe le coordinate: in `physanalysis` sono un `Graph1D`, l'equivalente di `TGraphErrors` di ROOT.

## Leggere le misure da un file

Le misure sono in un file di testo a quattro colonne: L e T, poi i loro errori. Qui lo scriviamo dal codice; di solito lo avrai già.

```python
from pathlib import Path

import numpy as np
from physanalysis import Graph1D, pol1

Path("pendolo.txt").write_text("""\
# L [m]   T [s]   eL [m]   eT [s]
0.400   1.266   0.002   0.004
0.501   1.420   0.002   0.004
0.599   1.555   0.002   0.004
0.698   1.679   0.002   0.004
0.799   1.791   0.002   0.004
0.898   1.903   0.002   0.004
1.000   2.009   0.002   0.004
1.103   2.099   0.002   0.004
1.199   2.196   0.002   0.004
""")

misure = Graph1D.from_file("pendolo.txt")
print(misure.n_points, "punti")
print(misure.x[:3], misure.y[:3], misure.yerr[:3])
```

```text
9 punti
[0.4   0.501 0.599] [1.266 1.42  1.555] [0.004 0.004 0.004]
```

- **Le colonne** sono lette come `x y ex ey`, come fa ROOT. Con due colonne sono `x y`, con tre `x y ey`.
- **Le righe con `#`** sono commenti e vengono saltate.
- **Un CSV di Excel in italiano** usa il punto e virgola e la virgola decimale: `Graph1D.from_file("pendolo.csv", delimiter=";", decimal=",", skiprows=1)`, dove `skiprows=1` salta l'intestazione.

Se i numeri sono già in Python, il grafico si crea direttamente: `Graph1D(L, T, xerr=0.002, yerr=0.004)`. Un errore può essere un numero, uguale per tutti i punti, o un array.

## Linearizzare

T non è lineare in L, mentre T² lo è. Gli errori si propagano: se y = T², allora σ_y = 2T · σ_T.

```python
L, T = misure.x, misure.y
quadrati = Graph1D(L, T**2, xerr=misure.xerr, yerr=2 * T * misure.yerr)

ax = quadrati.Draw(label="misure")
ax.set_xlabel("L [m]")
ax.set_ylabel("T² [s²]")
```

![T² in funzione di L](img/manual-3-points.png)

## Il fit di una retta

`pol1` è la retta p0 + p1·x. Cominciamo con il chi quadro, che usa solo gli errori su y:

```python
fit = quadrati.Fit(pol1, method="chi2")
print(fit.report())
```

```text
Fit of pol1 from 0.4 to 1.199 (9 points)
Method: chi-square

Fit statistics
------------------------------------------------
Mode                 : fit
Data points          : 9
Free parameters      : 2
Degrees of freedom   : 7
Chi-square           : 6.19383
Reduced chi-square   : 0.884833
p-value              : 0.517308

Parameters
------------------------------------------------
p0                   = 0.00341214 +/- 0.0133168
p1                   = 4.01813 +/- 0.0176923

Parameter correlation matrix
------------------------------------------------
[[ 1.      -0.94113]
 [-0.94113  1.     ]]
```

Dalla pendenza p1 = 4π²/g si ricava g, propagando l'errore:

```python
p1 = fit.function.GetParameter("p1")
errore_p1 = fit.function.GetParError("p1")
g = 4 * np.pi**2 / p1
errore_g = g * errore_p1 / p1
print(f"g = {g:.3f} ± {errore_g:.3f} m/s²")
```

```text
g = 9.825 ± 0.043 m/s²
```

## Errori su entrambi gli assi

Anche L ha un errore. Un errore su x sposta il punto in orizzontale; per una retta di pendenza p1 equivale a un errore p1·σ_x in verticale, che il chi quadro ignora. Quando ci sono `xerr` e `yerr`, il metodo predefinito è **ODR** (*orthogonal distance regression*), che li usa entrambi:

```python
fit_odr = quadrati.Fit(pol1)                     # "auto": ODR, perché ci sono xerr e yerr
p1 = fit_odr.function.GetParameter("p1")
errore_p1 = fit_odr.function.GetParError("p1")
g = 4 * np.pi**2 / p1
print(f"g = {g:.3f} ± {g * errore_p1 / p1:.3f} m/s²")
print(f"chi2/ndf = {fit_odr.chi2:.1f}/{fit_odr.ndf}, p-value = {fit_odr.p_value:.2f}")
```

```text
g = 9.830 ± 0.051 m/s²
chi2/ndf = 4.8/7, p-value = 0.69
```

| Errori forniti | Metodo scelto da `Fit` |
|---|---|
| solo `yerr` | chi quadro |
| `xerr` e `yerr` | ODR |
| nessuno | minimi quadrati, con l'errore stimato dalla dispersione dei punti |

Con `method="chi2"` si forza il chi quadro anche quando ci sono errori su x.

Il [settimo notebook](../notebooks_ita/07_riflessione_brewster.ipynb) mostra su una curva non lineare quanto cambiano il chi quadro e gli errori dei parametri aggiungendo gli errori su x, e confronta ODR con la varianza efficace di ROOT.

## Residui e pull

Un buon fit lascia **pull**, cioè scarti divisi per l'errore, distribuiti attorno a zero e quasi tutti tra −2 e 2. Si vedono bene sotto il grafico, con `CanvasSplit`:

```python
from physcanvas import CanvasSplit, Function, GraphErrors, HLine

with CanvasSplit(ratio=0.3) as (sopra, sotto):
    sopra.draw(GraphErrors(L, T**2, xerr=quadrati.xerr, yerr=quadrati.yerr, label="misure")
               .color("black"))
    sopra.draw(Function.from_fit(fit_odr, label="fit ODR").color("red"))
    sopra.y_title("T² [s²]")
    sopra.legend()
    sotto.draw(GraphErrors(L, fit_odr.pulls, yerr=1.0).color("black"))
    sotto.draw(HLine(0).color("red"))
    sotto.x_title("L [m]")
    sotto.y_title("Pull")
```

![Fit e pull](img/manual-3-pulls.png)

`fit.residuals` contiene gli scarti, `fit.pulls` gli scarti divisi per l'errore. Un andamento regolare nei pull, per esempio una curva a forma di U, indica che la funzione non è adatta, anche se il chi quadro è buono.

## Fissare un parametro

Il modello prevede che la retta passi per l'origine. Possiamo imporlo fissando p0 a zero:

```python
retta = pol1(0, 1.3)                             # una funzione tra L = 0 e L = 1,3 m
retta.SetParameters(0, 4)
retta.FixParameter("p0", 0)
fit_origine = quadrati.Fit(retta)
p1 = retta.GetParameter("p1")
g = 4 * np.pi**2 / p1
print(f"g = {g:.3f} ± {g * retta.GetParError('p1') / p1:.3f} m/s²")
print(f"chi2/ndf = {fit_origine.chi2:.1f}/{fit_origine.ndf}")
```

```text
g = 9.815 ± 0.017 m/s²
chi2/ndf = 4.9/8
```

Con un parametro in meno l'errore su g si riduce, ma solo se l'ipotesi è vera. In un pendolo reale L va misurata fino al centro di massa: un errore sistematico su L si manifesterebbe come un'intercetta diversa da zero, e fissarla a zero lo nasconderebbe. Il confronto tra i due chi quadri aiuta a decidere.

## Riepilogo

| Per | Codice |
|---|---|
| leggere un file | `Graph1D.from_file("misure.txt")` |
| creare punti | `Graph1D(x, y, xerr=, yerr=)` |
| disegnarli | `g.Draw()`, o `GraphErrors` su una canvas |
| fit | `fit = g.Fit(pol1)`; `method="chi2"` per ignorare gli errori su x |
| qualità del fit | `fit.chi2`, `fit.ndf`, `fit.p_value`, `fit.pulls` |
| fissare un parametro | `f.FixParameter("p0", 0)` |
| pull sotto il grafico | `fit_figure(fit)`, o `CanvasSplit` per farlo a mano |

Errori asimmetrici e altri dettagli sono nella pagina [Punti sperimentali](punti.md). Prossimo capitolo: [Funzioni e simulazioni](manuale-4-funzioni.md).
