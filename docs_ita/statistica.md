# Statistica

[Indice](README.md)

## Intervalli per conteggi e frazioni

```python
from physanalysis import binomial_interval, poisson_interval

basso, alto = poisson_interval(5)                        # media di Poisson, con 5 eventi
basso, alto = binomial_interval(70, 100, method="wilson")
```

Entrambe accettano `confidence_level` (predefinito 1σ) e array. I metodi binomiali sono `"wilson"`, `"clopper-pearson"` e `"jeffreys"`.

## Limiti di Feldman-Cousins

Intervallo sul numero di eventi di segnale, con fondo noto. Passa da solo da intervallo a limite superiore e non dà mai valori negativi.

```python
from physanalysis import feldman_cousins

basso, alto = feldman_cousins(4, 3.0, confidence_level=0.90)     # osservati, fondo atteso
```

- Se `basso` è 0, il segnale non è stato osservato e `alto` è il limite superiore.
- Riproduce le tabelle dell'articolo originale (Phys. Rev. D 57, 3873).
- Il fondo è considerato noto **esattamente**: la sua incertezza non è inclusa. Per un limite superiore che ne tenga conto, usa il [metodo CLs](#limiti-con-il-metodo-cls).

## Fondo dalle bande laterali

Nella ricerca di un picco stretto, il fondo si può stimare dai dati. Per ogni bin dello spettro si escludono i bin vicini, si adatta un polinomio di Chebyshev a quelli sui due lati e lo si interpola nel mezzo. È il metodo della ricerca dell'U-boson di KLOE. Bastano un istogramma e la risoluzione:

```python
import numpy as np
from scipy.stats import norm
from physanalysis import Histogram1D, SidebandFit, cls_limit, sideband_scan

rng = np.random.default_rng(4)
edges = np.linspace(0.52, 0.98, 231)                     # 2 MeV
x = 0.5 * (edges[1:] + edges[:-1])
h = Histogram1D(counts=rng.poisson(1300 - 900 * (x - 0.75)), edges=edges)

scan = sideband_scan(h, resolution=0.002)
print(scan.report())
scan.Draw(label="dati")
background = scan.background             # un istogramma, con i suoi errori
scan.save("sidebands.txt")
```

`resolution` è la deviazione standard del segnale. Se cambia lungo lo spettro, si dà una funzione. Per esempio, in uno spettro di massa al quadrato:

```python
def resolution(m2):                      # m = sqrt(m2), nota entro 5 MeV
    return max(0.0005, 2 * np.sqrt(max(m2, 0)) * 0.005)

m2 = Histogram1D(rng.normal(0.1, 0.06, 200000), bins=120, range=(-0.05, 0.25))
scan = sideband_scan(m2, resolution, inner=3, outer=12)
```

Le opzioni, uguali per `sideband_scan` e `SidebandFit`:

| Opzione | Significato |
|---|---|
| `resolution` | σ del segnale, un numero o una funzione; se manca, la larghezza dei bin |
| `inner=3` | σ escluse per lato: ogni bin toccato da questo intervallo resta fuori dal fit |
| `outer=15` | σ per lato a cui finiscono le bande |
| `min_bins=9` | con una `resolution`, numero minimo di bin di ogni banda |
| `degree=(1, 2, 3, 4, 5)` | gradi da provare, o uno solo |
| `selection` | `"likelihood-ratio"`: il grado più basso che gli altri non migliorano; `"chi2"`: χ²/ndf più vicino a 1, come nell'analisi di KLOE |
| `method` | `"poisson"`, `"chi2"` o `"auto"`, come in `h.Fit` |
| `shape` | funzione nota che moltiplica il polinomio, per esempio l'interferenza ρ-ω |
| `xmin`, `xmax` | limiti dei bin usati |
| `one_sided` | accetta i bordi dello spettro, con una sola banda: `True` per la scansione |
| `centers` | solo per la scansione: posizioni da studiare, invece di tutti i bin |

Il risultato della scansione è un `SidebandScan`, con un valore per posizione: `center`, `n_background`, `error`, `n_observed`, `significance`, `degree`, `p_value`, `one_sided`... `scan.fits` contiene i singoli `SidebandFit`. Posizioni vicine condividono gran parte dei dati e non sono indipendenti.

Ai bordi, dove c'è una sola banda (fuori dalle linee tratteggiate di `Draw`), il polinomio viene estrapolato, al massimo di grado 3, e gli errori sono molto più grandi.

### Una sola posizione

```python
side = SidebandFit(h, 0.701, resolution=0.002)
print(side.report())
side.Draw()

expected = np.diff(norm.cdf(side.data.edges, 0.701, 0.002))  # un evento di segnale
limit = cls_limit(side.data, side.background, Histogram1D(counts=expected, edges=side.data.edges),
                  background_error=side.relative_error)
```

- `n_background` è il fondo in tutta la finestra. `stat_error` viene dalle fluttuazioni delle bande, `model_error` è la variazione con un polinomio di due gradi in più, `error` li combina e `relative_error` è il valore da dare a `cls_limit`.
- I bin di `background` sono molto correlati, perché vengono dalla stessa curva: sommando i loro errori in quadratura si sottostima il totale. Usa `error`, oppure `covariance`.
- `candidates` contiene i risultati di tutti i gradi provati, e `confidence_band(level=0.95)` la curva con la sua banda.

**Tutti gli errori sono a 1σ**, mentre `GetConfidenceIntervals` di ROOT dà il 95% se non si chiede altro.

Il metodo richiede un segnale molto più stretto delle bande: uno largo viene assorbito dal polinomio. Se il polinomio non descrive le bande, un avviso suggerisce che cosa cambiare. In spettri simulati di varie forme gli errori hanno contenuto il valore vero nel 63-75% dei casi, e in circa il 90% con una sola banda. Sono medie: dove la curvatura cambia in fretta può essere meno, quindi controlla con spettri simulati simili ai tuoi.

### Limiti lungo tutto lo spettro

`sideband_limits` ripete la scansione e, per ogni posizione, calcola il limite superiore CLs sul numero di eventi di segnale e il p-value del solo fondo:

```python
from physanalysis import sideband_limits

search = sideband_limits(h, resolution=0.002, variations=True)
print(search.report())
search.Draw()                            # limiti osservati e attesi, bande a 1 e 2σ
search.Draw("P")                         # p-value locali
search.save("limits.txt")

print(search.global_p_value(20, rng=1).report())         # meglio almeno 200 spettri
```

| Opzione | Significato |
|---|---|
| `signal` | funzione `signal(edges, center)`: eventi attesi in ogni bin per un evento prodotto; se manca, una gaussiana |
| `variations` | altre impostazioni del fit, per la sistematica: `True` per una lista standard, o per esempio `[{"outer": 10}, {"degree": 4}]` |
| `confidence_level=0.9` | livello di confidenza dei limiti |
| `calculation` | `"exact"` usa `cls_limit`; `"gaussian"` è un'approssimazione veloce per molti eventi; `"auto"` la sceglie se ogni finestra ha almeno 5000 eventi di fondo |
| `one_sided=False` | senza `centers`, studia solo le posizioni con le bande complete |

Le altre opzioni sono quelle di `SidebandFit`. In uno spettro di massa al quadrato il segnale non è una gaussiana, e la sua forma va data:

```python
def signal(edges, m2):                   # gaussiana in m, larga 5 MeV
    m = np.sqrt(np.clip(edges, 0, None))
    return np.diff(norm.cdf(m, np.sqrt(max(m2, 1e-6)), 0.005))

centers = m2.centers[(m2.centers > 0.05) & (m2.centers < 0.1)]
search = sideband_limits(m2, resolution, centers, signal=signal, outer=12)
height = search.histogram("observed", per_bin=True)
```

Il risultato è un `SidebandLimits`, con un valore per posizione:

- `observed`, `expected`, `band_1sigma` e `band_2sigma` sono i limiti, in eventi totali. Con `per_bin=True`, o `Draw("B")`, si ha il numero di eventi nel bin centrale, da confrontare con i dati. Ogni bin è un'ipotesi separata: non vanno sommati.
- `n_signal` ed `error` sono gli eventi di segnale che descrivono meglio l'eccesso; `p_value` e `significance` dicono quanto è improbabile con il solo fondo.
- `background_error` è l'errore relativo sul fondo: `fit_error`, mediato entro ±1σ perché tra posizioni vicine oscilla a caso, e `systematic`, lo scarto quadratico medio delle variazioni. Le variazioni usano in parte dati diversi, quindi contengono anche fluttuazioni statistiche: la sistematica è prudente.
- `global_p_value` tiene conto di tutte le posizioni provate, con spettri simulati, e restituisce un `GlobalPValue`. Un p-value locale piccolo, da solo, non basta. `width` è la larghezza della significanza negli spettri simulati: sotto 1 i risultati sono prudenti, sopra 1 ottimistici.

Il [nono notebook](../notebooks_ita/09_fondo_bande_laterali.ipynb) mostra un'analisi completa, e che cosa succede quando la risoluzione è troppo larga.

## Limiti con il metodo CLs

Limite superiore su un segnale di forma nota, per esempio un picco nascosto in uno spettro. Usa l'intero istogramma, come `TLimit` di ROOT.

```python
import numpy as np
from physanalysis import Histogram1D, cls_limit, cls_test

rng = np.random.default_rng(1)
bordi = np.linspace(0, 10, 21)
centri = 0.5 * (bordi[1:] + bordi[:-1])
picco = np.exp(-0.5 * ((centri - 5) / 0.7) ** 2)

fondo = Histogram1D(counts=np.full(20, 8.0), edges=bordi)            # eventi attesi
segnale = Histogram1D(counts=picco / picco.sum(), edges=bordi)       # area 1
dati = Histogram1D(counts=rng.poisson(8.0, 20), edges=bordi)

limite = cls_limit(dati, fondo, segnale, confidence_level=0.90)
print(limite.report())
limite.observed                          # numero massimo di eventi di segnale
limite.expected, limite.band_1sigma, limite.band_2sigma
```

- Il limite è il fattore per cui moltiplicare `segnale`. Se `segnale` ha area 1, è un numero di eventi.
- `expected` è il limite mediano che si otterrebbe senza segnale; le due bande contengono il 68% e il 95% degli esperimenti.
- `background_error=0.02` e `signal_error=0.05` aggiungono incertezze relative sulle normalizzazioni, qui il 2% e il 5%. Le incertezze sulla *forma* non sono incluse.
- Con `None` al posto dei dati si calcola solo il limite atteso.
- Al posto degli istogrammi si possono dare array o, per un solo conteggio, numeri: `cls_limit(6, 7.4, 1)`.

Per provare un segnale preciso, previsto da una teoria:

```python
prova = cls_test(dati, fondo, segnale.scale(30))
prova.CLs, prova.CLb, prova.CLsb         # escluso al 90% se CLs < 0.1
```

I risultati sono di tipo `CLsLimit` e `CLsResult`. Le probabilità sono calcolate senza simulazioni, quindi non fluttuano da una chiamata all'altra. Il [terzo notebook](../notebooks_ita/03_limite_u_boson.ipynb) mostra un'analisi completa.

| | Feldman-Cousins | CLs |
|---|---|---|
| Dati | un conteggio | un conteggio o un istogramma |
| Risultato | intervallo o limite | solo limite superiore |
| Copertura | quella dichiarata, o poco più | più alta di quella dichiarata, per prudenza |
| Incertezze | non incluse | sulle normalizzazioni |

## Intervalli dalla verosimiglianza

Con pochi dati gli errori non sono simmetrici. Il profilo di verosimiglianza li calcola dalla forma reale della curva:

```python
import numpy as np
from physanalysis import Histogram1D, expo, gaus, profile_interval_from_fit

rng = np.random.default_rng(3)
h = Histogram1D(rng.normal(5, 1, 60), bins=20, range=(0, 10))
fit = h.Fit(gaus)
basso, alto = profile_interval_from_fit(fit, parameter=1)        # 1 = Mean
```

Funziona con `h.Fit`, `Fit` e `UnbinnedFit`. Per una funzione −ln L scritta da te:

```python
from physanalysis import delta_nll_scan, profile_likelihood_interval

misure = rng.normal(10, 2, 50)

def nll(p):
    mu, sigma = p
    return np.sum(0.5 * ((misure - mu) / sigma) ** 2) + misure.size * np.log(sigma)

minimo = [misure.mean(), misure.std()]
basso, alto = profile_likelihood_interval(nll, minimo, 0, bounds=[(None, None), (0.1, None)])
valori, delta = delta_nll_scan(nll, minimo, 0, bounds=[(None, None), (0.1, None)])
```

`delta` è Δ(−ln L): 1σ corrisponde a 0,5. Il punto di partenza deve essere il minimo.

## Confronto tra due ipotesi

Il test del rapporto di verosimiglianza confronta un modello semplice con uno che lo contiene:

```python
from physanalysis import likelihood_ratio_test

dati = np.concatenate([rng.normal(5, 0.3, 60), 10 * rng.random(500)])
h = Histogram1D(dati, bins=50, range=(0, 10))

modello = (gaus + expo)(0, 10)
modello.FixParameter("gaus_Mean", 5).FixParameter("gaus_Sigma", 0.3)
solo_fondo = h.Fit(expo)
completo = h.Fit(modello, p0=[5, 5, 0.3, *solo_fondo.parameters])

q, p = likelihood_ratio_test(completo.nll, solo_fondo.nll, n_extra_params=1)
```

Se posizione e larghezza del segnale sono fissate in anticipo, la significatività è circa √q. Se invece si cerca il picco migliore, va corretta: vedi il [secondo notebook](../notebooks_ita/02_segnale_su_fondo.ipynb).

## Toy Monte Carlo

`ToyStudy` ripete l'esperimento molte volte, per controllare che un fit sia senza distorsioni e con errori corretti.

```python
from physanalysis import Fit, ToyStudy

x = np.arange(10.0)

def retta(x, a, b):
    return a * x + b

studio = ToyStudy(
    fit_factory=lambda y: Fit(retta, x, y, p0=[5, 20], method="poisson"),
    data_generator=lambda: rng.poisson(retta(x, 5, 20)).astype(float),
    n_toys=200,
    true_values=[5, 20],
    parameter_names=["a", "b"],
).run()

print(studio.report())
studio.pull_mean(0), studio.pull_std(0)  # attesi: 0 e 1
studio.coverage(parameter=0)             # atteso: circa 0.68
```

`fit_factory` crea il fit **senza** chiamare `.run()`: lo fa `ToyStudy`.

| Gruppo | Nomi |
|---|---|
| Convergenza | `n_converged`, `n_failed`, `convergence_rate` |
| Distorsione | `bias(i)`, `bias_significance(i)`, `pulls(i)`, `pull_mean(i)`, `pull_std(i)` |
| Copertura | `coverage(livello, parameter=i)` |
| Valori | `fitted_values(i)`, `fitted_errors(i)` |
| Istogrammi | `fitted_histogram(i)`, `pull_histogram(i)`, `chi2_histogram()`, `p_value_histogram()` |

Il risultato di ogni toy è un `ToyResult`, con `converged`, `parameters`, `errors`, `chi2`, `ndf`, `p_value` e `nll`.

## Incertezze sistematiche

### `SystematicBand`

Somma in quadratura più variazioni di un istogramma.

```python
from physanalysis import SystematicBand

nominale = Histogram1D(rng.normal(50, 10, 5000), bins=20, range=(0, 100))
su = Histogram1D(counts=nominale.counts * 1.04, edges=nominale.edges)
giu = Histogram1D(counts=nominale.counts * 0.97, edges=nominale.edges)

banda = SystematicBand(nominale)
banda.add("scala", su, giu)
banda.add("luminosità", np.full(20, 0.02), relative=True)    # 2% in ogni bin, simmetrica
banda.total_errors(include_stat=False)                   # errore per bin
h_su, h_giu = banda.envelope()
print(banda.report())
```

Altri metodi: `names`, `breakdown()`, `relative_errors()`, `remove(nome)`. Se manca la variazione verso il basso, si usa quella speculare. Con `SystematicBand(nominale, symmetrise=True)` le due variazioni vengono mediate. Ogni variazione è una `SystematicVariation`, con `delta_up` e `delta_down`.

Le sorgenti sono considerate **indipendenti** tra loro.

### `MorphedTemplate`

Passa con continuità dal nominale alle variazioni, in funzione di un parametro θ: 0 è il nominale, +1 e −1 le due variazioni.

```python
from physanalysis import MorphedTemplate

forma = MorphedTemplate(nominale, su, giu, name="scala")
forma.evaluate(0.5)                      # contenuti a metà strada verso "su"
forma.as_histogram(-1.0)                 # uguale a "giu"
```

L'interpolazione è lineare in θ, con pendenze diverse per θ positivo e negativo, e prosegue oltre ±1.
