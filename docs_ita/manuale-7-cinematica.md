# Manuale 7: cinematica

[Indice](README.md) · Capitolo precedente: [Statistica](manuale-6-statistica.md) · Capitolo successivo: [Salvare e riprendere il lavoro](manuale-8-file.md)

In fisica delle particelle le misure sono quadrivettori: energia e impulso di ogni particella. In questo capitolo ricostruiamo la massa di una particella dai prodotti del suo decadimento, applichiamo una trasformazione di Lorentz e simuliamo un decadimento in tre corpi, fino al diagramma di Dalitz.

Le unità sono GeV, con c = 1, e i quadrivettori sono nell'ordine `(E, px, py, pz)`.

## Quadrivettori e massa invariante

Un pione neutro decade in due fotoni. Dalle loro energie e direzioni si ricostruisce la massa del pione, la stessa in ogni sistema di riferimento:

```python
import numpy as np
from physanalysis import four_vector, invariant_mass, mass

gamma1 = four_vector(0.60, 0.60, 0.0, 0.0)               # lungo x
angolo = np.radians(15.8)                                # apertura tra i due fotoni
gamma2 = four_vector(0.40, 0.40 * np.cos(angolo), 0.40 * np.sin(angolo), 0.0)

print(f"massa di un fotone: {mass(gamma1):.3f} GeV")
print(f"massa invariante dei due fotoni: {invariant_mass(gamma1, gamma2):.4f} GeV")
```

```text
massa di un fotone: 0.000 GeV
massa invariante dei due fotoni: 0.1347 GeV
```

È proprio la massa del π⁰, 0,135 GeV: per due fotoni m² = 2E₁E₂(1 − cos θ). Le funzioni accettano anche array di forma `(N, 4)`, cioè N particelle in una volta: la stessa riga di codice ricostruisce la massa di milioni di eventi.

## Una particella in moto

Per una sola particella `LorentzVector` è più comodo: ha come proprietà massa, impulso, angoli, β e γ. Un muone con 1 GeV di impulso:

```python
from physanalysis import LorentzVector

m_mu = 0.10566
muone = LorentzVector(np.sqrt(1.0**2 + m_mu**2), 0.0, 0.0, 1.0)
print(f"m = {muone.mass:.5f} GeV, p = {muone.p:.3f} GeV, γ = {muone.gamma:.2f}")
print(f"vita media nel laboratorio: {muone.gamma * 2.197:.1f} µs")
print(f"percorso medio: {muone.gamma * np.linalg.norm(muone.beta) * 2.197e-6 * 3e8:.0f} m")

a_riposo = muone.boost(-muone.beta)                      # nel sistema del muone
print(f"a riposo: E = {a_riposo.E:.5f} GeV, p = {a_riposo.p:.3f} GeV")
```

```text
m = 0.10566 GeV, p = 1.000 GeV, γ = 9.52
vita media nel laboratorio: 20.9 µs
percorso medio: 6238 m
a riposo: E = 0.10566 GeV, p = 0.000 GeV
```

La dilatazione dei tempi porta la vita media da 2,2 µs a circa 21 µs: per questo i muoni prodotti in alta atmosfera arrivano al suolo. `boost(v)` applica una trasformazione di Lorentz con velocità v; con −β si passa nel sistema in cui la particella è ferma.

## Un decadimento in tre corpi

`GenPhaseSpace`, come `TGenPhaseSpace` di ROOT, genera decadimenti distribuiti secondo lo **spazio delle fasi**, cioè senza dinamica. Prendiamo il mesone D⁰ fermo che decade in K⁻ π⁺ π⁰:

```python
from physanalysis import GenPhaseSpace, Histogram2D, invariant_mass2

M_D, M_K, M_PI, M_PI0 = 1.8648, 0.4937, 0.1396, 0.1350
decadimento = GenPhaseSpace([M_D, 0, 0, 0], [M_K, M_PI, M_PI0], rng=8)
eventi = decadimento.generate_unweighted(20000)          # forma (20000, 3, 4)
print(eventi.shape, decadimento.check_conservation(eventi))

kaone, pione, pione0 = eventi[:, 0], eventi[:, 1], eventi[:, 2]
m2_kpi = invariant_mass2(kaone, pione)                   # GeV²
m2_pipi = invariant_mass2(pione, pione0)
```

```text
(20000, 3, 4) True
```

`check_conservation` verifica che energia e impulso si conservino in ogni evento. L'indice centrale di `eventi` sceglie la particella, nell'ordine delle masse.

## Il diagramma di Dalitz

Due masse invarianti al quadrato descrivono completamente un decadimento in tre corpi. Nel loro piano, il **diagramma di Dalitz**, lo spazio delle fasi riempie in modo uniforme una regione delimitata dalla cinematica:

```python
from physcanvas import Canvas, Hist2DPlot

piano = ((0.3, 3.1), (0.0, 2.0))
dalitz = Histogram2D(m2_kpi, m2_pipi, bins=(60, 60), range=piano)

with Canvas() as c:
    c.draw(Hist2DPlot(dalitz).colorbar_title("Eventi"))
    c.x_title("m²(K⁻π⁺) [GeV²]")
    c.y_title("m²(π⁺π⁰) [GeV²]")
```

![Diagramma di Dalitz: solo spazio delle fasi](img/manual-7-dalitz.png)

## Aggiungere la dinamica

Nella realtà il decadimento passa spesso per una **risonanza**, per esempio il K*(892) che decade in K⁻π⁺. La dinamica entra come *elemento di matrice*: una funzione dell'evento che dice quanto è probabile. Con `generate_weighted` ogni evento riceve un peso proporzionale a quella probabilità:

```python
M_KSTAR, GAMMA_KSTAR = 0.8955, 0.047

def risonanza(evento):
    m2 = invariant_mass2(evento[0], evento[1])
    larghezza2 = (M_KSTAR * GAMMA_KSTAR) ** 2
    breit_wigner = larghezza2 / ((m2 - M_KSTAR**2) ** 2 + larghezza2)    # 1 al picco
    return 0.2 + breit_wigner                            # più una parte non risonante

impulsi, pesi = decadimento.generate_weighted(20000, matrix_element=risonanza)
pesi = pesi * 20000 / pesi.sum()                         # in totale, 20000 eventi
dalitz_kstar = Histogram2D(invariant_mass2(impulsi[:, 0], impulsi[:, 1]),
                           invariant_mass2(impulsi[:, 1], impulsi[:, 2]),
                           bins=(60, 60), range=piano, weights=pesi)

with Canvas() as c:
    c.draw(Hist2DPlot(dalitz_kstar).colorbar_title("Eventi"))
    c.x_title("m²(K⁻π⁺) [GeV²]")
    c.y_title("m²(π⁺π⁰) [GeV²]")
```

![Diagramma di Dalitz con la risonanza K*](img/manual-7-dalitz-kstar.png)

La risonanza appare come una banda verticale a m² = 0,80 GeV², sopra la parte non risonante distribuita come lo spazio delle fasi. I pesi sono stati riscalati perché la loro somma sia il numero di eventi: conta solo il loro rapporto. **I pesi vanno sempre passati agli istogrammi**, con `weights=`: senza, si vedrebbe di nuovo lo spazio delle fasi. Se servono eventi tutti con lo stesso peso, come quelli di un esperimento vero, c'è `generate_unweighted(n, matrix_element=..., matrix_element_max=...)`. Il [quarto notebook](../notebooks_ita/04_decadimento_muone.ipynb) mostra l'effetto della dinamica nel decadimento del muone.

## Tabelle di eventi

`Events` raccoglie più grandezze per gli stessi eventi, come i rami di un `TTree` di ROOT. Si possono selezionare eventi con una condizione, come un taglio di analisi:

```python
from physanalysis import Events, Histogram1D

tabella = Events({"m2_kpi": m2_kpi, "m2_pipi": m2_pipi}, metadata={"decadimento": "D0 -> K- pi+ pi0"})
tabella["impulsi"] = eventi                              # anche array a più dimensioni
print(tabella.n_events, tabella.branches)

taglio = tabella.filter(tabella["m2_pipi"] > 1.0)
print(f"eventi con m²(π⁺π⁰) > 1 GeV²: {taglio.n_events}")
proiezione = Histogram1D(taglio["m2_kpi"], bins=40, range=(0.3, 3.1))
```

```text
20000 ('m2_kpi', 'm2_pipi', 'impulsi')
eventi con m²(π⁺π⁰) > 1 GeV²: 6991
```

`filter` restituisce una nuova tabella con gli eventi che soddisfano la condizione; `select(["m2_kpi"])` sceglie invece i rami. Nel [capitolo 8](manuale-8-file.md) salveremo la tabella su file.

## Riepilogo

| Per | Codice |
|---|---|
| un quadrivettore | `four_vector(E, px, py, pz)`, o `LorentzVector` |
| massa e massa invariante | `mass(p)`, `invariant_mass(p, q)`, `invariant_mass2` |
| boost | `boost(p, v)`, `boost_to_rest(p, riferimento)`, `LorentzVector.boost` |
| decadimenti | `GenPhaseSpace(padre, masse)`, `generate_unweighted(n)` |
| dinamica | `generate_weighted(n, matrix_element=)`, con `weights=` negli istogrammi |
| istogrammi 2D | `Histogram2D(x, y)`, `Hist2DPlot` |
| tabelle | `Events({...})`, `filter`, `select` |

Le altre funzioni (pseudorapidità, impulso trasverso, separazioni angolari…) sono nella pagina [Cinematica ed eventi](cinematica.md). Prossimo capitolo: [Salvare e riprendere il lavoro](manuale-8-file.md).
