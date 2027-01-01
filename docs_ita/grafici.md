# Grafici con `physcanvas`

[Indice](README.md)

Per un grafico veloce bastano `h.Draw()`, `g.Draw()` e `f.Draw()`, descritti in [Istogrammi](istogrammi.md), [Punti sperimentali](punti.md) e [Funzioni](funzioni.md). Questa pagina riguarda i grafici più curati.

`physcanvas` funziona anche senza `physanalysis`: accetta qualsiasi oggetto con gli stessi attributi, per esempio `counts` ed `edges` per un istogramma.

## La canvas attiva

Come in ROOT, l'ultima canvas creata è quella attiva: `h.Draw()`, `g.Draw()` e `f.Draw()` disegnano lì.

```python
import numpy as np
from physanalysis import Graph1D, Histogram1D, gaus
from physcanvas import Canvas

rng = np.random.default_rng(1)
h = Histogram1D(rng.normal(5, 0.5, 1000), bins=50, range=(0, 10))
g = Graph1D([1, 2, 3], [2.1, 3.9, 6.2], yerr=0.2)

c = Canvas("Distribuzione di massa", style="root")
h.Draw("E", label="dati")
gaus(0, 10, [80, 5, 0.5]).Draw("same", color="red", label="modello")
c.x_title("Massa [GeV]")
c.save("massa.pdf")

c2 = Canvas("Confronto")
c2.Divide(2, 1)                          # due riquadri affiancati
h.Draw()                                 # nel primo
c2.cd(2).logy()
g.Draw("AP")                             # nel secondo
c.cd()                                   # torna attiva la prima canvas
```

- **Senza `"same"`** il nuovo disegno sostituisce quello presente. Restano i titoli e le scale logaritmiche.
- **Senza una canvas** `Draw()` apre una figura nuova.
- **I riquadri** si numerano da 1, riga per riga. I metodi della canvas (`x_title`, `logy`, `draw`…) agiscono su quello scelto con `cd`.
- Se crei una figura con Matplotlib, la canvas non è più attiva finché non chiami `c.cd()`.

> **In Jupyter** le figure si chiudono alla fine di ogni cella, e con loro la canvas attiva. Per continuare un disegno in un'altra cella, comincia con `c.cd()`.

| Metodo | Uso |
|---|---|
| `cd()`, `cd(n)` | rende attiva la canvas, o il suo riquadro n |
| `Divide(colonne, righe)` | divide una canvas ancora vuota |
| `Divide(2, 2, share="xy", labels=True)` | assi in comune (`"x"` lungo le colonne, `"y"` lungo le righe) e lettere (a), (b), (c), (d) |
| `clear()` | svuota il riquadro corrente |
| `drawing()` | stile della canvas per i comandi di Matplotlib: `with c.drawing() as ax: ax.plot(x, y)` |

`active_canvas()` restituisce la canvas attiva, oppure `None`.

### Vedere le figure nel terminale

Nel terminale Python, Matplotlib apre la finestra di una figura solo con `plt.show()` o `c.show()`. Per vederla subito, come in ROOT, attiva la modalità interattiva:

```python
import physcanvas

physcanvas.set_interactive(True)         # ogni Draw() e ogni Canvas aprono subito la finestra
g.Draw()
physcanvas.set_interactive(False)        # torna al comportamento di Matplotlib
```

- **Il prompt resta libero**: puoi continuare a dare comandi con la finestra aperta, e la figura si aggiorna.
- **Le figure già create** compaiono appena chiami `set_interactive(True)`.
- **Il blocco `with`** chiude la figura alla fine: nel terminale usa la canvas senza `with`.
- **Negli script** lasciala spenta: con la modalità interattiva `plt.show()` non aspetta, e lo script finisce chiudendo le finestre. In Jupyter non serve.

### Grafici che si aggiornano

`c.update()` ridisegna la canvas mentre il programma continua, per esempio durante una presa dati. `c.animate()` prepara un'animazione i cui fotogrammi sono già noti, e la salva come GIF.

```python
import numpy as np
from physanalysis import Histogram1D
from physcanvas import Canvas

rng = np.random.default_rng(1)
h = Histogram1D(bins=50, range=(0, 10))
c = Canvas("Presa dati")
for _ in range(10):
    h.fill(rng.normal(5, 1, 100))        # i dati nuovi
    h.Draw("HIST")
    if not c.update(0.05):               # finestra chiusa: basta
        break
c.show()

c = Canvas("Onda")
c.x_range(0, 10).y_range(-1, 1)
x = np.linspace(0, 10, 200)
line, = c.axes.plot([], [])
animation = c.animate(lambda n: line.set_data(x[:n], np.sin(x[:n])), range(0, 201, 20))
animation.save("onda.gif")
c.show()
```

| Metodo | Uso |
|---|---|
| `update(pause=0.01)` | mostra la canvas com'è adesso e lascia alla finestra `pause` secondi per rispondere, come `c->Update()` seguito da `gSystem->ProcessEvents()`. Restituisce `False` se la finestra è stata chiusa |
| `animate(frame, frames, interval=50, repeat=False)` | `frame(i)` modifica la canvas per il fotogramma `i`; `interval` è in millisecondi. Restituisce l'animazione, che si salva con `save("file.gif")` |

- **In Jupyter** `update` sostituisce l'output della cella, comprese le righe già stampate, e restituisce sempre `True`: metti un limite al ciclo. L'animazione compare come GIF.
- **`frame` deve dipendere solo da `i`**: per mostrare e per salvare viene eseguita di nuovo dall'inizio.
- **Non aggiornare a ogni evento**: un disegno richiede centesimi di secondo. Bastano pochi aggiornamenti al secondo.

Il [capitolo 9 del manuale](manuale-9-dal-vivo.md) spiega come costruire un grafico dal vivo passo per passo. L'[ottavo notebook](../notebooks_ita/08_animazione.ipynb) parte da questi esempi e costruisce un piccolo monitor online per una DAQ.

## `Canvas` in modo esplicito

Con `c.draw(...)` si vede sempre dove finisce ogni disegno, qualunque sia la canvas attiva: è il modo più sicuro per i grafici elaborati.

```python
import numpy as np
from physanalysis import Efficiency, Fit, Histogram1D, Histogram2D, SystematicBand, ToyStudy, gaus
from physcanvas import Canvas, ConfidenceBand, Function, GraphErrors, HistPlot

rng = np.random.default_rng(1)
h = Histogram1D(rng.normal(5, 0.5, 1000), bins=50, range=(0, 10))
fit = h.Fit(gaus)

with Canvas("Distribuzione di massa", style="root") as c:
    c.draw(HistPlot(h, label="dati").color("black"), option="E")
    c.draw(ConfidenceBand.from_fit(fit, label="banda a 1σ").fill_color("red").fill_alpha(0.2))
    c.draw(Function.from_fit(fit, label="fit").color("red"))
    c.x_title("Massa [GeV]")
    c.y_title("Eventi")
    c.legend()
    c.save(["massa.pdf", "massa.png"])
    c.show()
```

> **Il blocco `with` chiude la figura quando finisce.** Per vederla, chiama `c.show()` prima della fine, anche in Jupyter. Lo stile vale solo per la canvas; dentro il blocco vale anche per i comandi di Matplotlib.

| Metodo | Uso |
|---|---|
| `draw(oggetto, option=)` | disegna un oggetto o direttamente un istogramma |
| `graph(x, y)`, `graph_errors(x, y, xerr=, yerr=)` | scorciatoie per i grafici di punti |
| `title`, `x_title`, `y_title` | titoli |
| `x_range(a, b)`, `y_range(a, b)`, `logx()`, `logy()` | assi |
| `grid()`, `minor_ticks()` | griglia e tacche secondarie |
| `annotate(testo, x=, y=, bold=)` | testo; le coordinate vanno da 0 a 1 |
| `legend()` | legenda degli oggetti con `label` |
| `twin_y(titolo)` | secondo asse y, restituisce un nuovo `Canvas` |
| `save(file)`, `show()`, `close()`, `tight_layout()` | uscita |

`c.axes` e `c.figure` sono gli oggetti di Matplotlib: si può usare qualsiasi suo comando. `Canvas(ax=...)` disegna su assi già esistenti.

### Legenda personalizzata

```python
from physcanvas import Legend

with Canvas() as c:
    punti = HistPlot(h)
    c.draw(punti, option="E")
    c.legend(Legend().position("upper left").title("Campioni").frame(False)
             .font_size(10).columns(1).alpha(0.8).add(punti, "dati"))
```

## Stili e colori

```python
from physcanvas import Palette, Style, available_styles, style_preset

available_styles()                       # default, publication, lecture, root, atlas, cms, minimal, nab
style_preset("lecture")                  # parametri di Matplotlib
Palette.available()                      # okabe_ito, wong, atlas, cms, tab10, grayscale

with Canvas(palette="okabe_ito") as c:   # un colore diverso per ogni oggetto
    c.draw(HistPlot(h))
    c.draw(HistPlot(h.scale(0.5)))

p = Palette("okabe_ito")
p.next(), p[2], p.reset()
Palette.colors("cms")                    # l'elenco dei colori
```

- `lecture` ha caratteri grandi, adatti alla proiezione. `okabe_ito` è distinguibile anche da chi è daltonico.
- Gli stili `atlas`, `cms` e `nab` imitano solo l'aspetto: non usare i nomi delle collaborazioni su dati che non sono loro.

Ogni oggetto si modifica con metodi concatenabili: `color`, `alpha`, `line_color`, `line_style`, `line_width`, `marker_color`, `marker_style`, `marker_size`, `fill_color`, `fill_alpha`, `error_color`, `error_width`, `error_capsize`, `set_label`.

`Style` raccoglie le stesse impostazioni, per riusarle: `HistPlot(h, style=Style(color="navy", line_width=2))`. I nomi sono gli stessi dei metodi, tranne `marker` (simbolo), `capsize` ed `error_line_width`. Un oggetto `Style` non si modifica: `updated(...)` ne crea uno nuovo.

### Uno stile per tutte le figure

`set_style` fa quello che in ROOT fa `gROOT->SetStyle`: si chiama una volta, all'inizio, e vale per tutte le figure successive, comprese quelle di `h.Draw()` e di Matplotlib.

```python
from physcanvas import set_style

set_style("nab")                         # caratteri grandi, cornice spessa, tacche su tutti i lati
set_style("nab", {"font.size": 20})      # con qualche parametro di Matplotlib cambiato
h.Draw("E")
set_style()                              # torna alla situazione iniziale
```

- Una canvas con `style=` usa solo il suo stile, non quello della sessione.
- Lo stile `nab` viene dal `rootlogon.C` della collaborazione Nab, con la sua scala di colori per gli istogrammi 2D. La scala non è uniforme e può mostrare bordi che nei dati non ci sono: per i risultati è meglio `.colormap("viridis")`.

Per averlo sempre, come con `~/.rootlogon.C`, crea il file `~/.ipython/profile_default/startup/physcanvas.py`, che IPython e Jupyter eseguono all'avvio:

```text
from physcanvas import set_style
set_style("nab")
```

Chi riceve un tuo notebook non ha quel file: se l'aspetto conta, scrivi `set_style` anche nel notebook.

## Oggetti e opzioni

L'opzione si passa a `c.draw(oggetto, option="...")`. Le lettere si combinano.

| Oggetto | Disegna | Opzioni |
|---|---|---|
| `HistPlot(h)` | istogramma | `"H"` contorno (predefinita), `"HF"` pieno, `"E"` punti con errori |
| `Hist2DPlot(h2)` | mappa a colori | `"Z"` scala dei colori (predefinita) |
| `Graph(x, y)` | linea e punti | `"L"`, `"P"`, `"LP"` (predefinita) |
| `GraphErrors(x, y, xerr=, yerr=)` | punti con errori; per errori asimmetrici, due righe `(basso, alto)` | `"P"` (predefinita), `"L"`, `"LP"` |
| `Function(f, xmin, xmax, parameters=)` | curva | |
| `Function2D(f, xmin, xmax, ymin, ymax)` | mappa di f(x, y) | `"Z"` (predefinita), `"C"` curve di livello |
| `ConfidenceBand(x, basso, alto)` | banda | `"L"` aggiunge i bordi |
| `HistStack()` | istogrammi impilati | `"F"` (predefinita), `"L"` contorni, `"E"` errori totali |
| `EffPlot(eff)` | efficienza | `"P"` (predefinita), `"L"`, `"B"` linea a 1 |
| `SystematicBandPlot(banda)` | banda sistematica | `"S"` piena, senza tratteggio |
| `PullPlot(nomi, pull)` | pull dei parametri | `"B"` barre (predefinita), `"P"` punti, `"S"` fasce a 1σ e 2σ |

In `HistPlot` l'opzione `"E"` prevale sulle altre. Per avere istogramma pieno *e* punti, disegnalo due volte.

```python
from physcanvas import EffPlot, Function2D, Graph, Hist2DPlot, HistStack, SystematicBandPlot

h2 = Histogram2D(rng.normal(size=2000), rng.normal(size=2000), bins=(30, 30))
with Canvas() as c:
    c.draw(Hist2DPlot(h2).colormap("viridis").colorbar_title("Eventi"))

with Canvas() as c:
    c.draw(Function2D(lambda x, y: np.exp(-x**2 - y**2), -2, 2, -2, 2)
           .resolution(100, 100).colormap("plasma").clim(0, 1), option="ZC")

pila = HistStack().add(h.scale(0.3), label="fondo", color="C0").add(h, label="segnale", color="C1")
banda = SystematicBand(h).add("scala", np.full(h.n_bins, 0.05), relative=True)
with Canvas() as c:
    c.draw(pila, option="FE")
    c.draw(SystematicBandPlot(banda, include_stat=False).color("gray"))
    c.legend()
pila.total, pila.total_errors, pila.edges

totale = Histogram1D(counts=np.full(10, 50), edges=np.arange(11.0))
passati = Histogram1D(counts=rng.binomial(50, 0.8, 10), edges=np.arange(11.0))
with Canvas() as c:
    c.draw(EffPlot(Efficiency(passati, totale)), option="PB")

with Canvas() as c:
    c.draw(Graph([0, 1, 2], [0, 1, 4]).marker_style("s"), option="LP")
```

Altri metodi: `Function.from_fit`, `evaluate`, `sample`, `n_points`, `npoints`, `x_range`, `set_parameter`, `set_parameters`; `Function2D.log_scale`; `ConfidenceBand.from_fit`, `edges`.

### Linee, testo e forme

```python
from physcanvas import Arrow, Band, Box, HLine, Line, Text, VLine

with Canvas() as c:
    c.draw(h)
    c.draw(HLine(50).line_style("--"))
    c.draw(VLine(5).color("red"))
    c.draw(Band(4, 6).fill_color("gold").fill_alpha(0.2))        # orientation="horizontal" per y
    c.draw(Box(1, 10, 3, 40).fill_color("lightblue"))
    c.draw(Line(0, 0, 4, 40))
    c.draw(Arrow(8, 60, 5.5, 70))
    c.draw(Text(0.05, 0.9, "nota", coordinates="axes"))
```

## Due riquadri: `CanvasSplit`

Riquadro principale sopra, rapporto o pull sotto, con lo stesso asse x.

```python
from physcanvas import CanvasSplit

with CanvasSplit(ratio=0.3, top_title="Dati e fit") as (sopra, sotto):
    sopra.draw(HistPlot(h, label="dati").color("black"), option="E")
    sopra.draw(Function.from_fit(fit, label="fit").color("red"))
    sopra.y_title("Eventi")
    sopra.legend()
    sotto.draw(GraphErrors(h.centers, fit.pulls, yerr=1.0).color("black"))
    sotto.draw(HLine(0))
    sotto.x_title("Massa [GeV]")
    sotto.y_title("Pull")
    sopra.save("pull.png")               # salva entrambi i riquadri
```

Con i riquadri attaccati (`hspace=0`, il valore predefinito), se l'etichetta più alta dell'asse y di sotto toccherebbe la più bassa di quello di sopra, viene tolta, come in ROOT.

## Fit e pull in un comando: `fit_figure`

`fit_figure` disegna il risultato di un fit: dati, curva e componenti sopra, pull sotto. Accetta ciò che restituiscono `h.Fit`, `g.Fit` e `PeakFit(...).run()`. Serve `physcanvas` 0.9.0 o successivo.

```python
from physanalysis import pol1
from physcanvas import fit_figure

figura = fit_figure(h.Fit(gaus), x_title="Massa [GeV]", y_title="Eventi", labels={"data": "dati"})
figura.save("fit.pdf")

retta = fit_figure(g.Fit(pol1), lower="residual", style="root")
retta.top.draw(Text(0.6, 0.2, "pendolo", coordinates="axes"))    # si può aggiungere altro
```

| Opzione | Effetto |
|---|---|
| `lower="pull"` | sotto, (dati − fit) / errore, con le fasce a 1σ e 2σ (predefinita) |
| `lower="residual"`, `lower="ratio"` | sotto, dati − fit oppure dati / fit |
| `components=False` | non disegna i termini di una somma, né picchi e fondo di `PeakFit` |
| `labels={"data": "dati", "gaus": "segnale"}` | cambia i nomi nella legenda: `"data"`, `"fit"`, `"background"`, `"peaks"` o il nome di una funzione della somma |
| `legend=False` | toglie la legenda, che riporta anche χ²/ndf e p-value |
| `logy=True` | scala logaritmica, con un intervallo adatto ai dati |
| `style`, `ratio`, `top_title`, `width`, `height` | come in `CanvasSplit` |

- **I pull** di un buon fit stanno quasi tutti tra −2 e 2, senza un andamento regolare.
- **L'asse x** copre l'intervallo del fit.
- **Senza errori sui punti** χ² e p-value non compaiono, perché non direbbero nulla sulla bontà del fit.
- **Il risultato** è un `CanvasSplit`, con i riquadri `top` e `bottom`.

## Riquadro con i numeri: `StatsBox`

```python
from physcanvas import StatsBox

with Canvas() as c:
    c.draw(h)
    c.draw(StatsBox(h, position="upper right"))                  # eventi, media, deviazione
    c.draw(StatsBox(fit, parameter_names=fit.parameter_names, position="upper left"))
    c.draw(StatsBox.from_dict({"Run": "42"}, position="lower left").add_line("di prova"))
```

`clear()` toglie tutte le righe.

## Verosimiglianza e toy

```python
from physcanvas import ParameterScan, PullPlot, ScanAnimation, ScanPlot

scansione = ParameterScan.from_fit(fit, parameter=1, n_points=30)
scansione.interval_1sigma, scansione.interval_2sigma
with Canvas() as c:
    c.draw(scansione)
    c.x_title("Media")
    c.y_title("−2 Δ ln L")

x = np.arange(10.0)
studio = ToyStudy(lambda y: Fit(lambda x, a: a + 0 * x, x, y, p0=[20], method="poisson"),
                  lambda: rng.poisson(20, 10).astype(float), 50, true_values=[20]).run()
with Canvas() as c:
    c.draw(PullPlot.from_toy_study(studio), option="PS")
    c.draw(PullPlot.from_fit(fit, true_values=[80, 5, 0.5]))
```

- `ScanPlot(x, delta)` e `ParameterScan.from_arrays(x, delta)` disegnano una scansione già calcolata. Ricevono Δ(−ln L), come la restituisce `delta_nll_scan`, e mostrano −2Δ ln L: 1σ è a 1 e 2σ a 4.
- `ScanAnimation([(x, delta), ...]).to_gif("scansioni.gif")` crea un'animazione (richiede Pillow).

## Esportare

```python
from physcanvas import export_html, export_multi, export_svg

with Canvas() as c:
    c.draw(h)
    export_svg(c, "grafico")
    export_html(c, "grafico", title="Massa")                     # interattivo con mpld3
    export_multi(c, "figura", formats=["pdf", "png"], dpi=200)
```

Senza `mpld3`, con `interactive=False`, o se `mpld3` non è compatibile con la versione di Matplotlib (può accadere con Python 3.9), la pagina HTML contiene un'immagine fissa. Nell'ultimo caso compare un avviso.

## Esplorare in Jupyter: `HistWidget`

```python
from physcanvas import HistWidget

widget = HistWidget(h, x_label="Massa [GeV]", y_label="Eventi")
c = widget.to_canvas(rebin=2, x_min=3, x_max=7, log_y=True)      # versione fissa
c.close()
```

In un notebook, `widget.show()` mostra i cursori per unire i bin, cambiare l'intervallo e passare alla scala logaritmica. Richiede `ipywidgets`.
