# Manuale 2: grafici

[Indice](README.md) · Capitolo precedente: [Primi passi](manuale-1-primi-passi.md) · Capitolo successivo: [Misure con errori](manuale-3-misure.md)

`h.Draw()` basta per dare un'occhiata ai dati. Per una relazione o una tesi servono titoli, legende, bande e rette di riferimento: è il lavoro di `physcanvas`. Riprendiamo le misure del periodo del pendolo del [capitolo 1](manuale-1-primi-passi.md).

## La canvas

Una `Canvas` è un foglio su cui si disegnano degli **oggetti**: `HistPlot` per un istogramma, `Function` per una curva, `GraphErrors` per dei punti, e così via.

```python
import numpy as np
from physanalysis import Histogram1D, gaus
from physcanvas import Canvas, HistPlot

rng = np.random.default_rng(42)
periodi = rng.normal(2.006, 0.05, 300)
h = Histogram1D(periodi, bins=20, range=(1.8, 2.2))
fit = h.Fit(gaus)

with Canvas() as c:
    c.draw(HistPlot(h, label="misure"), option="E")
    c.title("Periodo del pendolo")
    c.x_title("Periodo [s]")
    c.y_title("Misure / 0,02 s")
    c.legend()
    c.save("periodo.pdf")
```

![Istogramma su una canvas](img/manual-2-canvas.png)

- **`c.draw(oggetto, option=...)`** disegna. Per `HistPlot` l'opzione `"E"` dà i punti con gli errori, `"H"` il contorno e `"HF"` l'istogramma pieno.
- **Il blocco `with`** chiude la figura alla fine, così non restano figure aperte. Per vederla in Jupyter o in uno script, chiama `c.show()` prima della fine del blocco.
- **`label`** è il nome dell'oggetto nella legenda.

## Aggiungere il fit

Il risultato di un fit si disegna come curva, con la sua **banda di confidenza**: la zona in cui cade la curva vera, tenendo conto degli errori dei parametri.

```python
from physcanvas import ConfidenceBand, Function

with Canvas() as c:
    c.draw(ConfidenceBand.from_fit(fit, label="banda a 1σ").fill_color("red").fill_alpha(0.2))
    c.draw(HistPlot(h, label="misure").color("black"), option="E")
    c.draw(Function.from_fit(fit, label="fit gaussiano").color("red"))
    c.x_title("Periodo [s]")
    c.y_title("Misure / 0,02 s")
    c.legend()
```

![Dati, fit e banda di confidenza](img/manual-2-fit.png)

Gli oggetti si disegnano nell'ordine in cui li passi a `draw`: la banda per prima, così resta dietro ai punti. Ogni oggetto si modifica con metodi concatenabili: `color`, `line_style`, `line_width`, `marker_style`, `fill_color`, `fill_alpha`…

## Griglia e rette di riferimento

Una griglia aiuta a leggere i valori. Le rette `VLine` e `HLine` segnano valori di riferimento, e `Band` evidenzia un intervallo.

```python
from physcanvas import Band, HLine, VLine

media = fit.function.GetParameter("Mean")
sigma = fit.function.GetParameter("Sigma")
altezza = fit.function.GetParameter("Constant")

with Canvas() as c:
    c.draw(Band(media - sigma, media + sigma, label="media ± σ").fill_color("gold").fill_alpha(0.3))
    c.draw(HistPlot(h, label="misure").color("black"), option="E")
    c.draw(Function.from_fit(fit).color("red"))
    c.draw(VLine(2.006, label="valore vero").color("blue").line_style("--"))
    c.draw(HLine(altezza / 2, label="metà altezza").color("gray").line_style(":"))
    c.grid()
    c.x_title("Periodo [s]")
    c.legend()
```

![Griglia, rette e fascia](img/manual-2-lines.png)

- **`VLine(x)` e `HLine(y)`** hanno la posizione nelle coordinate dei dati e attraversano tutto il riquadro. Per accorciarle: `VLine(x, ymin=0, ymax=0.5)` arriva a metà altezza del riquadro, perché `ymin` e `ymax` vanno da 0 a 1.
- **`Band(a, b)`** è una fascia verticale tra x = a e x = b; con `orientation="horizontal"` è orizzontale, tra y = a e y = b.
- **`c.grid()`** accetta gli argomenti di Matplotlib: `c.grid(linestyle=":", alpha=0.5)`, oppure `c.grid(which="both")` insieme a `c.minor_ticks()` per una griglia fitta. `c.grid(False)` la toglie.
- **Un segmento** tra due punti qualsiasi si disegna con `Line(x1, y1, x2, y2)`, una freccia con `Arrow`.

## Testo e numeri sul grafico

`StatsBox` scrive i risultati di un fit o le proprietà di un istogramma; `Text` scrive dove vuoi.

```python
from physcanvas import StatsBox, Text

with Canvas() as c:
    c.draw(HistPlot(h).color("black"), option="E")
    c.draw(Function.from_fit(fit).color("red"))
    c.draw(StatsBox(fit, parameter_names=["Altezza", "Media", "Sigma"], position="upper right"))
    c.draw(StatsBox(h, position="upper left"))
    c.draw(Text(0.03, 0.6, "cronometro a mano", coordinates="axes"))
    c.x_title("Periodo [s]")
```

![Riquadri con i numeri](img/manual-2-stats.png)

Con `coordinates="axes"` la posizione va da (0, 0), in basso a sinistra, a (1, 1), in alto a destra: il testo resta nello stesso punto anche se cambiano i dati. Senza, è in coordinate dei dati.

## Stili e colori

Lo **stile** cambia caratteri, spessori e aspetto generale; la **tavolozza** (*palette*) assegna un colore diverso a ogni oggetto. Confrontiamo due pendoli di lunghezza diversa:

```python
corto = Histogram1D(rng.normal(1.80, 0.05, 300), bins=30, range=(1.6, 2.4))
lungo = Histogram1D(rng.normal(2.20, 0.05, 300), bins=30, range=(1.6, 2.4))

with Canvas(style="lecture", palette="okabe_ito") as c:
    c.draw(HistPlot(corto, label="L = 0,80 m").fill_alpha(0.5), option="HF")
    c.draw(HistPlot(lungo, label="L = 1,20 m").fill_alpha(0.5), option="HF")
    c.x_title("Periodo [s]")
    c.legend()
```

![Stile per le lezioni e tavolozza Okabe-Ito](img/manual-2-style.png)

| Stile | Per |
|---|---|
| `default` | uso generale |
| `publication` | articoli e tesi |
| `lecture` | proiezione in aula: caratteri grandi |
| `root` | l'aspetto di ROOT |
| `minimal` | il minimo indispensabile |

La tavolozza `okabe_ito` si distingue anche in caso di daltonismo. Le altre sono elencate da `Palette.available()`.

### Uno stile per tutta la sessione

Per non ripetere `style=` in ogni canvas, scegli lo stile una volta sola, all'inizio, con `set_style`. Vale anche per `h.Draw()` e per le figure di Matplotlib:

```python
from physcanvas import set_style

set_style("lecture")      # da qui in poi tutte le figure
h.Draw("E")
set_style()               # torna allo stile iniziale
```

## Più riquadri e scala logaritmica

`Divide(colonne, righe)` divide la canvas; `cd(n)` sceglie il riquadro su cui agiscono i comandi successivi. Le code di una distribuzione si vedono meglio in scala logaritmica:

```python
tante = Histogram1D(rng.normal(2.006, 0.05, 20000), bins=40, range=(1.8, 2.2))

with Canvas(width=1000, height=400) as c:
    c.Divide(2, 1)
    c.cd(1)
    c.draw(HistPlot(tante), option="E")
    c.title("scala lineare")
    c.cd(2)
    c.draw(HistPlot(tante), option="E")
    c.logy()
    c.y_range(0.5, 5000)
    c.title("scala logaritmica")
```

![Due riquadri](img/manual-2-divide.png)

I riquadri si contano da 1, riga per riga. Gli intervalli degli assi si fissano con `x_range(a, b)` e `y_range(a, b)`.

## Lo stile di ROOT: la canvas attiva

Chi viene da ROOT può lavorare anche senza `c.draw`: l'ultima canvas creata è quella **attiva**, e `h.Draw()` disegna lì. `"same"` aggiunge al disegno invece di sostituirlo.

```python
c = Canvas(style="root")
h.Draw("E", label="misure")
gaus(1.8, 2.2, [50, 2.006, 0.05]).Draw("same", color="green", label="valori veri")
c.x_title("Periodo [s]")
c.legend()
c.save("confronto.png")
c.close()
```

![La canvas attiva](img/manual-2-active.png)

Per i grafici elaborati è più sicuro `c.draw(...)`: si vede sempre dove finisce ogni disegno.

## Vedere le figure

| Dove | Come |
|---|---|
| Jupyter | senza `with` la figura compare da sola; dentro `with` chiama `c.show()` |
| script | `c.show()`, oppure `plt.show()` alla fine |
| terminale Python | `physcanvas.set_interactive(True)`: le finestre si aprono e si aggiornano subito, come in ROOT |

Per un grafico che cambia mentre lo guardi, come durante una presa dati, vedi il [capitolo 9](manuale-9-dal-vivo.md).

Per tutto ciò che `physcanvas` non offre c'è Matplotlib: `c.axes` sono i suoi assi e `c.figure` la sua figura.

## Riepilogo

| Per | Codice |
|---|---|
| creare una canvas | `with Canvas(style=, palette=) as c:` |
| disegnare | `c.draw(HistPlot(h), option="E")`, `Function.from_fit(fit)`, `ConfidenceBand.from_fit(fit)` |
| titoli e legenda | `c.title`, `c.x_title`, `c.y_title`, `c.legend()` |
| griglia | `c.grid()`, `c.minor_ticks()` |
| rette e fasce | `VLine(x)`, `HLine(y)`, `Band(a, b)`, `Line`, `Arrow` |
| testo | `StatsBox(fit)`, `Text(x, y, "...")` |
| assi | `x_range`, `y_range`, `logx()`, `logy()` |
| più riquadri | `c.Divide(2, 1)`, `c.cd(n)` |
| salvare | `c.save("figura.pdf")` |

L'elenco completo di oggetti e opzioni è nella pagina [Grafici](grafici.md). Prossimo capitolo: [Misure con errori](manuale-3-misure.md).
