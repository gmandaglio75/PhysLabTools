# Manuale 6: statistica

[Indice](README.md) · Capitolo precedente: [Fit di istogrammi](manuale-5-fit-istogrammi.md) · Capitolo successivo: [Cinematica](manuale-7-cinematica.md)

Un fit dà dei numeri; la statistica dice quanto fidarsi. In questo capitolo vediamo come dare l'errore giusto a un conteggio o a un'efficienza, come decidere se c'è un segnale, come porre un limite quando non c'è, e come verificare con le simulazioni che un fit sia corretto.

## L'errore di un conteggio

Con n eventi osservati l'errore √n va bene solo se n è grande. Con pochi eventi l'intervallo corretto per la media di Poisson è **asimmetrico**:

```python
import numpy as np
from physanalysis import poisson_interval

for n in (0, 3, 100):
    basso, alto = poisson_interval(n)
    print(f"n = {n:3d}: [{basso:6.2f}, {alto:6.2f}]   √n = {np.sqrt(n):5.2f}")
```

```text
n =   0: [  0.00,   1.84]   √n =  0.00
n =   3: [  1.37,   5.92]   √n =  1.73
n = 100: [ 90.02, 111.03]   √n = 10.00
```

Con 0 eventi √n darebbe errore nullo, cosa che non ha senso; l'intervallo corretto arriva invece fino a circa 1,8 eventi. Con 100 eventi i due metodi coincidono quasi.

## L'efficienza di un rivelatore

L'efficienza è la frazione di particelle che il rivelatore vede. È un rapporto tra conteggi, ma non si tratta come una divisione qualsiasi: non può superare 1, e vicino a 0 e a 1 gli errori sono asimmetrici. Simuliamo un rivelatore che si accende sopra 2 GeV:

```python
from physanalysis import Efficiency, Histogram1D
from physcanvas import Canvas, EffPlot

rng = np.random.default_rng(6)
bordi = np.linspace(0, 5, 21)
centri = 0.5 * (bordi[1:] + bordi[:-1])
vera = 0.95 / (1 + np.exp(-(centri - 2) / 0.3))         # efficienza vera

totale = Histogram1D(counts=np.full(20, 40), edges=bordi)        # 40 particelle per bin
visti = Histogram1D(counts=rng.binomial(40, vera), edges=bordi)
eff = Efficiency(visti, totale)

with Canvas() as c:
    c.draw(EffPlot(eff, label="efficienza misurata").color("black"), option="PB")
    c.x_title("Energia [GeV]")
    c.y_title("Efficienza")
    c.legend()
```

![Efficienza con errori asimmetrici](img/manual-6-efficiency.png)

`eff.values`, `eff.lower` ed `eff.upper` contengono i valori e gli estremi degli intervalli; l'opzione `"B"` aggiunge la linea a 1. Il metodo predefinito è quello di Wilson; per i conteggi singoli c'è `binomial_interval`.

### Il fit della curva di accensione

Una curva così si descrive con una sigmoide: un plateau, la soglia in cui si arriva a metà e la larghezza del passaggio. Fittarla come un grafico non funziona: nei bin con efficienza 0 o 1 un errore è nullo, e il chi quadro non sa che farsene. `eff.Fit` usa invece la **verosimiglianza binomiale**, come `TEfficiency::Fit` in ROOT: ogni bin conta come "k particelle viste su n", e i bin vuoti o pieni valgono come gli altri.

```python
from physanalysis import sigmoid
from physcanvas import Function

fit = eff.Fit(sigmoid)
for nome, valore, errore in zip(fit.parameter_names, fit.parameters, fit.errors):
    print(f"{nome:9s} = {valore:.3f} ± {errore:.3f}")

with Canvas() as c:
    c.draw(EffPlot(eff, label="efficienza misurata").color("black"), option="PB")
    c.draw(Function(fit.function, 0, 5, label="fit con la sigmoide").color("tab:blue"))
    c.x_title("Energia [GeV]")
    c.y_title("Efficienza")
    c.legend()
```

```text
Plateau   = 0.946 ± 0.013
Threshold = 1.953 ± 0.050
Width     = 0.290 ± 0.032
```

![Fit della curva di accensione](img/manual-6-efficiency-fit.png)

I valori veri della simulazione sono 0,95, 2 GeV e 0,3 GeV: il fit li ritrova entro gli errori.

- **Valori iniziali e limiti.** Sono la difficoltà tipica di questi fit. `sigmoid` stima da sola i valori iniziali (il plateau dai bin alti, la soglia dove si passa la metà) e tiene il plateau tra 0 e 1. Si possono comunque dare con `p0`, o con `SetParLimits` su una `sigmoid(0, 5)`.
- **Plateau al 100%.** Se il plateau arriva a 1, il fit lo fissa lì, lo segnala con un avviso e lo elenca in `fit.at_limit`; gli errori degli altri parametri sono calcolati con il plateau fisso.
- **Curve che scendono.** Una larghezza negativa fa scendere la curva, per esempio per un'inefficienza ad alta energia; la stima iniziale se ne accorge da sola.
- **Pochi eventi.** Con pochi eventi per bin gli errori sono approssimati; il risultato resta corretto, ma conviene verificarlo con toy Monte Carlo, come nell'ultima sezione.

Il [sesto notebook](../notebooks_ita/06_efficienza_scintillatore.ipynb) fa tutto il percorso su una curva di plateau: perché il chi quadro non va, che cosa succede con valori iniziali sbagliati, come leggerli dal grafico, e la scelta della tensione di lavoro.

## C'è un segnale?

Un piccolo picco a 5 GeV su un fondo piatto: è reale o è una fluttuazione? Il **test del rapporto di verosimiglianza** confronta il modello solo fondo con quello segnale più fondo:

```python
from physanalysis import expo, gaus, likelihood_ratio_test

dati = np.concatenate([rng.normal(5, 0.3, 50), rng.uniform(0, 10, 500)])
h = Histogram1D(dati, bins=50, range=(0, 10))

solo_fondo = h.Fit(expo)
modello = (gaus + expo)(0, 10)
modello.FixParameter("gaus_Mean", 5).FixParameter("gaus_Sigma", 0.3)
completo = h.Fit(modello, p0=[5, 5, 0.3, *solo_fondo.parameters])

q, p = likelihood_ratio_test(completo.nll, solo_fondo.nll, n_extra_params=1)
print(f"q = {q:.1f}, p-value = {p:.2g}, significatività ≈ {np.sqrt(q):.1f} σ")
```

```text
q = 23.4, p-value = 1.3e-06, significatività ≈ 4.8 σ
```

- **q** è il doppio della differenza tra i −ln L dei due fit: più è grande, più il segnale migliora la descrizione dei dati.
- **La significatività √q** vale solo perché posizione e larghezza del picco sono fissate **prima** di guardare i dati. Se si cerca il picco più alto in tutto lo spettro, la probabilità di trovarne uno per caso cresce: è l'*effetto look-elsewhere*, spiegato nel [secondo notebook](../notebooks_ita/02_segnale_su_fondo.ipynb).
- In fisica delle particelle si parla di *evidenza* da 3σ e di *scoperta* da 5σ.

## Nessun segnale: un limite superiore

In una finestra in cui ci aspettiamo 3 eventi di fondo ne osserviamo 4. Il segnale non è stato visto, ma quanto potrebbe essere grande al massimo? Il metodo di **Feldman e Cousins** dà l'intervallo per il numero di eventi di segnale:

```python
from physanalysis import feldman_cousins

for osservati in (4, 10):
    basso, alto = feldman_cousins(osservati, 3.0, confidence_level=0.90)
    print(f"{osservati:2d} osservati, fondo 3: segnale in [{basso:.2f}, {alto:.2f}] al 90%")
```

```text
 4 osservati, fondo 3: segnale in [0.00, 5.60] al 90%
10 osservati, fondo 3: segnale in [2.63, 13.50] al 90%
```

Con 4 eventi l'intervallo parte da 0: è un **limite superiore**. Con 10 eventi l'intervallo non comprende lo 0: il segnale c'è. Il passaggio da limite a intervallo è automatico, e l'intervallo non contiene mai valori negativi.

## Il limite su un picco: CLs

Se il segnale ha una forma nota, per esempio un picco in uno spettro, conviene usare tutti i bin, non una sola finestra. È ciò che fa il metodo **CLs**, usato negli esperimenti di fisica delle particelle:

```python
from physanalysis import cls_limit

forma = np.exp(-0.5 * ((centri - 2.5) / 0.2) ** 2)      # picco a 2,5 GeV, sui bin di prima

fondo = Histogram1D(counts=np.full(20, 10.0), edges=bordi)       # eventi attesi per bin
segnale = Histogram1D(counts=forma / forma.sum(), edges=bordi)   # area 1
osservati = Histogram1D(counts=rng.poisson(10.0, 20), edges=bordi)

limite = cls_limit(osservati, fondo, segnale, confidence_level=0.90)
print(f"limite osservato: {limite.observed:.1f} eventi")
basso, alto = limite.band_1sigma
print(f"limite atteso:    {limite.expected:.1f} eventi, banda a 1σ [{basso:.1f}, {alto:.1f}]")
```

```text
limite osservato: 9.9 eventi
limite atteso:    9.8 eventi, banda a 1σ [6.9, 14.4]
```

- Poiché il segnale ha area 1, il limite è un **numero di eventi**: un segnale più grande è escluso al 90%.
- **Il limite atteso** è quello che si otterrebbe in media senza segnale; la banda contiene il 68% degli esperimenti simulati. Un limite osservato fuori dalla banda è un indizio da approfondire.
- `background_error=` e `signal_error=` aggiungono incertezze relative sulle normalizzazioni. Il [terzo notebook](../notebooks_ita/03_limite_u_boson.ipynb) porta il limite fino alla sezione d'urto e all'accoppiamento.

## Errori asimmetrici dalla verosimiglianza

Gli errori di `fit.report()` vengono dalla curvatura della verosimiglianza nel minimo, cioè la approssimano con una parabola. Con pochi dati la curva non è una parabola e gli errori veri sono asimmetrici. Il **profilo di verosimiglianza** li calcola dalla forma reale:

```python
from physanalysis import profile_interval_from_fit
from physcanvas import ParameterScan

pochi = Histogram1D(rng.normal(5, 1, 25), bins=20, range=(0, 10))
fit = pochi.Fit(gaus)
sigma = fit.parameters[2]
basso, alto = profile_interval_from_fit(fit, parameter=2)        # 2 = Sigma
print(f"sigma = {sigma:.2f} ± {fit.errors[2]:.2f} (parabola)")
print(f"sigma = {sigma:.2f} -{sigma - basso:.2f} +{alto - sigma:.2f} (profilo)")

scansione = ParameterScan.from_fit(fit, parameter=2, n_points=40)
with Canvas() as c:
    c.draw(scansione)
    c.x_title("Sigma")
    c.y_title("−2 Δ ln L")
```

```text
sigma = 0.92 ± 0.13 (parabola)
sigma = 0.92 -0.12 +0.15 (profilo)
```

![Profilo di verosimiglianza](img/manual-6-profile.png)

L'intervallo a 1σ è dove la curva −2 Δ ln L resta sotto 1; a 2σ, sotto 4.

## Il fit è corretto? I toy Monte Carlo

Come si sa che un fit restituisce il valore vero, con l'errore giusto? Lo si ripete su molti esperimenti simulati con parametri noti: i **pull**, (valore trovato − valore vero) / errore, devono avere media 0 e deviazione standard 1. È ciò che fa `ToyStudy`.

```python
from physanalysis import Fit, ToyStudy
from physcanvas import PullPlot

x = np.arange(10.0)

def retta(x, a, b):
    return a * x + b

studio = ToyStudy(
    fit_factory=lambda y: Fit(retta, x, y, p0=[5, 20], method="poisson"),
    data_generator=lambda: rng.poisson(retta(x, 5, 20)).astype(float),
    n_toys=300,
    true_values=[5, 20],
    parameter_names=["a", "b"],
).run()

for i, nome in enumerate(["a", "b"]):
    print(f"{nome}: media dei pull {studio.pull_mean(i):+.2f}, "
          f"deviazione {studio.pull_std(i):.2f}, copertura {studio.coverage(parameter=i):.2f}")

with Canvas() as c:
    c.draw(PullPlot.from_toy_study(studio), option="PS")
    c.x_title("Media dei pull, con le fasce a 1σ e 2σ")
```

```text
a: media dei pull -0.11, deviazione 0.98, copertura 0.70
b: media dei pull +0.01, deviazione 1.00, copertura 0.71
```

![Pull dei toy Monte Carlo](img/manual-6-toys.png)

- **`fit_factory`** riceve i dati simulati e crea il fit, senza chiamare `.run()`.
- **`data_generator`** simula un esperimento con i valori veri.
- **La copertura** è la frazione di toy in cui l'intervallo a 1σ contiene il valore vero: deve essere circa 0,68.

Media dei pull lontana da 0 vuol dire un fit distorto; deviazione diversa da 1, errori sbagliati. Con `studio.pull_histogram(0)` si ottiene l'istogramma dei pull, da fittare con una gaussiana.

## Riepilogo

| Domanda | Strumento |
|---|---|
| errore di un conteggio | `poisson_interval(n)` |
| errore di un'efficienza | `Efficiency(passati, totale)`, `binomial_interval` |
| c'è un segnale? | `likelihood_ratio_test(nll1, nll0, n_extra_params=)` |
| limite su un conteggio | `feldman_cousins(osservati, fondo)` |
| limite su un picco | `cls_limit(dati, fondo, segnale)` |
| errori asimmetrici | `profile_interval_from_fit`, `ParameterScan` |
| il fit è corretto? | `ToyStudy`, `PullPlot` |

Incertezze sistematiche e altri dettagli sono nella pagina [Statistica](statistica.md). Prossimo capitolo: [Cinematica](manuale-7-cinematica.md).
