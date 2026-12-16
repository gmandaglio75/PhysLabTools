# Cinematica ed eventi

[Indice](README.md)

I quadrivettori sono array con ordine `(E, px, py, pz)` e c = 1. L'ultima dimensione deve valere 4: `(4,)` per una particella, `(N, 4)` per N eventi.

## Funzioni sui quadrivettori

```python
import numpy as np
from physanalysis import four_vector, invariant_mass, pt, eta, delta_r

p1 = four_vector(5.0, 1.0, 2.0, 3.0)
p2 = four_vector(4.0, -1.0, 0.5, 2.0)
invariant_mass(p1, p2)                   # massa del sistema; accetta più particelle
pt(p1), eta(p1), delta_r(p1, p2)
```

| Funzione | Risultato |
|---|---|
| `four_vector(E, px, py, pz)` | costruisce uno o più quadrivettori |
| `spatial(p)`, `momentum(p)`, `momentum2(p)` | parte spaziale, modulo dell'impulso, quadrato |
| `minkowski_dot(p, q)` | prodotto scalare, metrica (+, −, −, −) |
| `mass(p)`, `mass2(p)` | massa e massa al quadrato |
| `invariant_mass(p, q, ...)`, `invariant_mass2(...)` | massa invariante della somma |
| `pt(p)`, `phi(p)`, `theta(p)` | impulso trasverso, angolo azimutale, angolo polare |
| `eta(p)`, `rapidity(p)` | pseudorapidità e rapidità |
| `delta_phi(p, q)`, `delta_r(p, q)` | separazioni angolari |
| `transverse_mass(p, q)` | massa trasversa |
| `beta(p)`, `gamma(v)` | velocità (vettore) e fattore di Lorentz; `gamma` riceve una velocità |
| `boost(p, v)`, `boost_to_rest(p, riferimento)` | trasformazioni di Lorentz |

`mass` restituisce NaN per vettori di tipo spazio.

```python
from physanalysis import beta, boost, boost_to_rest

a_riposo = boost_to_rest(p1, p1)         # (m, 0, 0, 0)
boost(a_riposo, beta(p1))                # di nuovo p1
```

## `LorentzVector`

Comodo per una singola particella. Per molti eventi usa gli array, molto più veloci.

```python
from physanalysis import LorentzVector

a = LorentzVector(5.0, 1.0, 2.0, 3.0)
b = LorentzVector.from_array(p2)
(a + b).mass
```

Proprietà: `E`, `px`, `py`, `pz`, `p`, `pt`, `mass`, `theta`, `phi`, `eta`, `rapidity`, `beta`, `gamma`. Metodi: `boost(v)`, `+`, `-`.

## `GenPhaseSpace`: decadimenti

Genera decadimenti in n corpi secondo lo spazio delle fasi, come `TGenPhaseSpace`.

```python
from physanalysis import GenPhaseSpace

gen = GenPhaseSpace([3.0, 0, 0, 0], [0.1396, 0.1396, 0.4976], rng=42)
eventi = gen.generate_unweighted(500)    # forma (500, 3, 4)
m12 = invariant_mass(eventi[:, 0], eventi[:, 1])
gen.check_conservation(eventi)           # True

impulsi, pesi = gen.generate(500)        # eventi con peso
```

Un elemento di matrice aggiunge la dinamica. Riceve un evento di forma `(particelle, 4)` e restituisce un numero non negativo. Il [quarto notebook](../notebooks_ita/04_decadimento_muone.ipynb) ne mostra l'effetto sul decadimento del muone.

```python
def risonanza(evento):
    m = invariant_mass(evento[0], evento[1])
    return 1 / ((m - 0.77) ** 2 + 0.075**2)

impulsi, pesi = gen.generate_weighted(500, matrix_element=risonanza)
piatti = gen.generate_unweighted(200, matrix_element=risonanza,
                                 matrix_element_max=1 / 0.075**2)
```

| Metodo | Uso |
|---|---|
| `set_decay(padre, masse)` | cambia il decadimento |
| `generate_one()`, `get_decay(i)` | un evento; la particella i dell'ultimo evento |
| `generate(n)`, `generate_weighted(n)` | eventi con peso |
| `generate_unweighted(n, return_trials=, max_trials=)` | eventi tutti con lo stesso peso |
| `generate_events(n)` | come `generate`, ma restituisce un `Events` |
| `generate_to_file(n, file)` | molti eventi, a blocchi, in un file ROOT |
| `save(file, eventi, pesi)`, `load(file)` | NPZ o ROOT, secondo l'estensione |
| `get_nt()`, `get_weight_max()`, `check_conservation(eventi)` | informazioni e controllo |

Per chi viene da ROOT esistono anche `SetDecay`, `Generate`, `GetDecay`, `GetNt`, `GetWtMax` e `GenerateUnweighted`.

> Se usi `generate`, ricordati di passare i pesi agli istogrammi: `Histogram1D(m, weights=pesi)`.

## `Events`: tabelle di eventi

Raccoglie più array con lo stesso numero di eventi, come i rami di un `TTree`.

```python
from physanalysis import Events

tabella = Events({"m12": m12}, metadata={"energia": 3.0})
tabella["p"] = eventi                    # anche array a più dimensioni
tabella.n_events, tabella.branches

selezione = tabella.filter(tabella["m12"] > 1.0)
solo_masse = tabella.select(["m12"])
```

| Metodo | Uso |
|---|---|
| `add(nome, valori)`, `remove(nome)` | aggiunge o toglie un ramo |
| `filter(maschera)`, `select(nomi)` | sceglie eventi o rami, in un nuovo oggetto |
| `keys()`, `values()`, `items()`, `as_dict()` | accesso come a un dizionario |
| `copy()` | copia |
| `save_npz`, `load_npz`, `save_root`, `load_root` | vedi [File](file.md) |
