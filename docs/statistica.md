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
- Il fondo è considerato noto **esattamente**: la sua incertezza non è inclusa.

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

Se posizione e larghezza del segnale sono fissate in anticipo, la significatività è circa √q. Se invece si cerca il picco migliore, va corretta: vedi il [secondo notebook](../notebooks/02_segnale_su_fondo.ipynb).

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
