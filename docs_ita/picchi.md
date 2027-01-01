# Picchi

[Indice](README.md)

Negli spettri di un rivelatore (gamma, alfa, di massa) i picchi stanno sopra un fondo che varia lentamente. `physanalysis` fa tre passi, come `TSpectrum` di ROOT:

| Passo | Metodo | In ROOT |
|---|---|---|
| stimare il fondo sotto i picchi | `h.background()` | `TSpectrum::Background` |
| trovare i picchi | `h.find_peaks(sigma)` | `TSpectrum::Search` |
| fittarli tutti insieme, con il fondo | `picchi.Fit()` o `PeakFit` | `TSpectrumFit` |

Tutti richiedono bin di larghezza uguale. Il [quinto notebook](../notebooks_ita/05_spettro_gamma.ipynb) li usa su uno spettro gamma completo, fino alla calibrazione e al riconoscimento di una sorgente.

## Un esempio: uno spettro gamma

Un fondo che scende, la riga del ¹³⁷Cs a 662 keV e le due del ⁶⁰Co a 1173 e 1332 keV. La risoluzione del rivelatore peggiora con l'energia:

```python
import numpy as np
from physanalysis import Histogram1D

rng = np.random.default_rng(1)
risoluzione = lambda E: np.sqrt(1.0 + 0.004 * E)                # sigma in keV
fondo = rng.exponential(400, 60000)
righe = [(662, 8000), (1173, 3000), (1332, 3000)]                # Cs-137 e Co-60
energie = np.concatenate([fondo] + [rng.normal(E, risoluzione(E), n) for E, n in righe])
h = Histogram1D(energie, bins=750, range=(0, 1500))              # bin da 2 keV

picchi = h.find_peaks(sigma=2.5)            # larghezza attesa, in keV
print(picchi.report())                      # posizioni, altezze, significatività
fit = picchi.Fit("expo", widths="sqrt")     # tre gaussiane più un fondo esponenziale
print(fit.areas, fit.area_errors)           # eventi in ogni picco: circa 8000, 3000, 3000
```

## Il fondo

```python
fondo_stimato = h.background(iterations=20)     # un nuovo Histogram1D
netto = h - fondo_stimato                       # solo i picchi
```

- **Algoritmo.** È SNIP: ogni bin viene sostituito dalla media dei vicini a distanza p, se è più bassa, per p da 1 a `iterations`. I picchi più stretti della finestra spariscono, il fondo resta.
- **`iterations`.** Deve superare la larghezza dei picchi in bin, circa 4 sigma. Con valori troppo grandi il fondo smette di seguire le curve dello spettro.
- **`smoothing`.** Prima di SNIP lo spettro viene smussato con una gaussiana larga `smoothing` bin, di default `iterations / 4`. **Senza smussare**, come fa ROOT, il fondo segue il bordo inferiore delle fluttuazioni e risulta sistematicamente basso. Con `smoothing=0` si ottiene l'algoritmo originale.

La funzione `snip(conteggi, iterations)` fa lo stesso calcolo su un array.

## La ricerca

```python
picchi = h.find_peaks(sigma=2.5, threshold=4, xmin=500)
picchi.positions                   # posizioni, da sinistra a destra
picchi.heights                     # altezze sopra il fondo, in conteggi per bin
picchi.significances               # quante deviazioni standard sopra le fluttuazioni
picchi.background                  # il fondo stimato con SNIP
```

Il risultato è un `PeakSearch`; `picchi.n_peaks`, o `len(picchi)`, è il numero di picchi trovati.

- **Il filtro.** Lo spettro viene confrontato con una gaussiana larga `sigma`, a cui si sottrae la media su ±6 sigma: risponde ai picchi di quella larghezza e non a un fondo costante o lineare, nemmeno ai bordi dello spettro.
- **La soglia è statistica.** La varianza dell'uscita del filtro si calcola dai conteggi, e un picco è accettato se supera `threshold` deviazioni standard. In ROOT la soglia è invece una frazione del picco più alto: un picco piccolo ma significativo accanto a uno grande va perso.
- **`threshold`.** Con 4 (il default) su uno spettro di 1000 bin di solo fondo si trova un picco falso ogni cento spettri circa; con 3, uno ogni due. La significatività è *locale*: più bin si guardano, più fluttuazioni superano la soglia per caso.
- **`sigma`.** È la larghezza attesa, nelle unità di x. Picchi più stretti di mezzo bin non si possono trovare.
- **Picchi vicini.** Due picchi distanti meno di 3-4 sigma possono essere visti come uno solo. Il fit li separa, se gli si danno le due posizioni. Massimi più vicini di 2 sigma contano sempre come un picco solo, il più significativo: due gaussiane uguali così vicine hanno un unico massimo, e i massimi in più vengono dalle fluttuazioni su una struttura larga.
- **Bordi.** A meno di 2 sigma dagli estremi dell'istogramma non si cercano picchi: metà del picco starebbe fuori.

## Il fit

```python
from physanalysis import PeakFit

fit = picchi.Fit("pol1")                                 # dalle posizioni trovate
fit = PeakFit(h, [1173, 1332], 2.5, xmin=1100, xmax=1400).run()   # posizioni date a mano

fit.areas, fit.area_errors             # eventi in ogni picco
fit.positions, fit.position_errors     # medie
fit.sigmas, fit.sigma_errors           # larghezze
fit.peak(0)                            # il primo picco da solo, come Function1D
fit.background_function()              # il fondo da solo
print(fit.report())                    # parametri, correlazioni e tabella dei picchi
```

- **Il modello.** È una somma di gaussiane, ciascuna descritta dal suo numero di eventi `N1`, `N2`…, dalla media `Mean1`… e dalla larghezza, più un fondo. Il fit dà quindi direttamente gli eventi di ogni picco, con errori e correlazioni.
- **Il metodo.** Come `h.Fit`, usa la verosimiglianza di Poisson per gli istogrammi non pesati.
- **Il fondo.** `"pol0"`, `"pol1"` (default), `"pol2"`, `"pol3"`, `"expo"`, `"expo_pol2"` ed `"expo_pol3"` (esponenziale di un polinomio, sempre positivo), una funzione pronta come `pol2`, oppure `None`. È funzione di x misurato dal centro dell'intervallo del fit: lontano da x = 0 i parametri di un polinomio sarebbero quasi equivalenti, e i loro errori difficili da calcolare.
- **I valori iniziali** vengono dalla ricerca, o dalle posizioni date e da SNIP.
- **Le larghezze.**

| `widths` | Larghezza | Quando |
|---|---|---|
| `"common"` (default) | una sola per tutti i picchi | una parte ristretta dello spettro |
| `"sqrt"` | sigma² = Sigma0² + K · media | uno spettro ampio: rumore dell'elettronica più statistica della carica |
| `"free"` | una per picco | picchi ben separati |

Con picchi sovrapposti e larghezze libere i dati raramente bastano a fissare due larghezze: il fit allarga un picco e restringe l'altro, e gli errori non coprono più i valori veri. I test lo verificano con toy Monte Carlo: con `"common"` e `"sqrt"` gli eventi trovati si distribuiscono attorno ai veri come dicono i loro errori.

## Picchi con code e risonanze

Non tutti i picchi sono gaussiani. Con `shape` si sceglie la forma, uguale per tutti i picchi del fit:

| `shape` | Picco | Parametri, oltre a eventi e media |
|---|---|---|
| `"gaus"` (default) | solo risoluzione | `Sigma` |
| `"crystal_ball"` | gaussiana con una coda, per esempio per energia persa | `Sigma`, `Alpha`, `Power` |
| `"breit_wigner"` | risonanza, con risoluzione trascurabile | `Gamma1`, `Gamma2`… |
| `"relativistic_breit_wigner"` | la stessa, con la formula relativistica: x è una massa | `Gamma1`, `Gamma2`… |
| `"voigt"` | risonanza allargata dalla risoluzione | `Sigma`, `Gamma1`, `Gamma2`… |

```python
from physanalysis import crystal_ball

rng = np.random.default_rng(3)
righe_con_coda = [crystal_ball(50, 150, [1, m, 2, 1.2, 3]).GetRandom(6000, rng=rng) for m in (90, 115)]
h = Histogram1D(np.concatenate(righe_con_coda + [rng.uniform(50, 150, 5000)]),
                bins=200, range=(50, 150))
fit = PeakFit(h, [90, 115], 2, shape="crystal_ball", fixed={"Power": 3}).run()
print(fit.report())

x = np.concatenate([91.2 + 1.25 * rng.standard_cauchy(8000),               # larghezza 2.5
                    rng.uniform(70, 110, 4000)]) + rng.normal(0, 1.0, 12000)   # risoluzione 1
risonanza = Histogram1D(x, bins=160, range=(70, 110))
fit = PeakFit(risonanza, [91], 2, shape="voigt", fixed={"Sigma": 1.0}).run()
print(fit.gammas, fit.gamma_errors)
```

- **La coda** della Crystal Ball comincia a `Alpha` sigma dalla media e scende come una potenza di esponente `Power`. È a sinistra; per averla a destra si parte da un valore negativo: `start={"Alpha": -1.5}`.
- **`fixed` e `start`** fissano un parametro o ne cambiano il valore iniziale, per nome. Spesso i dati non bastano a determinare insieme `Alpha`, `Power` e il fondo: se la forma della coda si conosce da una simulazione o da una calibrazione, conviene fissarla.
- **Voigt.** `Sigma` e `Gamma` allargano il picco in modo simile. Se la risoluzione è nota, fissala: `Gamma` sarà molto più precisa. `Gamma` è la larghezza totale a metà altezza della risonanza.
- **Gli eventi** sono quelli di tutto il picco, comprese le code fuori dall'intervallo del fit, che per queste forme possono contare parecchi punti percentuali. Quelli nell'intervallo sono `fit.peak(0).Integral() / larghezza_del_bin`.
- **Le larghezze.** `widths` vale per `Sigma`, e per `Gamma` con le due Breit-Wigner, dove il default è `"free"`.
- **Che cosa non c'è.** Le risonanze si sommano senza interferenza e hanno una larghezza costante, che non dipende dalla massa: per ρ e ω insieme, o per la forma esatta della ρ, serve un modello dedicato con `h.Fit`. La forma relativistica non comprende la risoluzione.

### Risonanze larghe sopra un fondo curvo

Per una risonanza stretta le due Breit-Wigner coincidono. Se `Gamma` non è piccola rispetto alla massa serve quella relativistica:

```python
from physanalysis import expo_pol, relativistic_breit_wigner

fondo = expo_pol(2)(0.4, 1.6, [3, 5.6, -2.5]).GetRandom(70000, rng=rng)
rho = relativistic_breit_wigner(0.4, 1.6, [1, 0.775, 0.149]).GetRandom(20000, rng=rng)
spettro = Histogram1D(np.concatenate([fondo, rho]), bins=240, range=(0.4, 1.6))      # GeV

fit = PeakFit(spettro, [0.77], 0.05, shape="relativistic_breit_wigner", background="expo_pol2").run()
print(fit.positions, fit.gammas)
```

- **La differenza conta.** In spettri simulati con due risonanze relativistiche (0,775 e 1,275 GeV), la formula non relativistica sposta la prima massa di 2 MeV, più di una deviazione standard, e sovrastima del 10% gli eventi della seconda. Il χ² resta buono: **il fit non avverte dell'errore**.
- **Il fondo conta ancora di più.** Con un semplice `"expo"` al posto di `"expo_pol2"` le risonanze larghe assorbono la curvatura del fondo, e gli eventi risultano del tutto sbagliati. Qui il p-value del fit è quasi zero: controllalo sempre, e prova un grado in più.

## Disegnare

```python
from physcanvas import Canvas, VLine

with Canvas() as c:
    h.Draw("E", label="dati")                           # con il fit dei picchi
    picchi.background.Draw("same", label="fondo SNIP")
    for x in picchi.positions:
        c.draw(VLine(x).line_style(":"))
    c.x_range(1100, 1400)
    c.legend()
```
