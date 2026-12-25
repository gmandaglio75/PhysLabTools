# Manuale 9: grafici dal vivo e monitor online

[Indice](README.md) · Capitolo precedente: [Salvare e riprendere il lavoro](manuale-8-file.md)

Finora i dati c'erano già tutti. In laboratorio invece arrivano un po' alla volta, e conviene guardarli **mentre** arrivano: un cavo staccato o una soglia sbagliata si scoprono subito, non a fine giornata. In quest'ultimo capitolo costruiamo un grafico che si aggiorna, fino allo schema di un **monitor online**, il programma che controlla una presa dati (**DAQ**, *data acquisition*).

Serve `physcanvas` 0.8.0 o successivo. Gli esempi danno il meglio in uno script lanciato da terminale, dove si apre una vera finestra; funzionano anche in Jupyter.

## Un istogramma che si riempie

Un grafico dal vivo è un ciclo di quattro passi: leggi, accumula, ridisegna, lascia respirare la finestra. Simuliamo 300 misure del periodo del pendolo, che arrivano dieci alla volta:

```python
import numpy as np
from physanalysis import Histogram1D
from physcanvas import Canvas

rng = np.random.default_rng(42)
h = Histogram1D(bins=20, range=(1.8, 2.2))

c = Canvas("Presa dati")
c.x_title("Periodo [s]").y_title("Misure")
for _ in range(30):
    nuove = rng.normal(2.006, 0.05, 10)       # leggi
    h.fill(nuove)                             # accumula
    h.Draw("HIST")                            # ridisegna
    c.title(f"{h.entries:.0f} misure")
    if not c.update(0.05):                    # la finestra respira; se è chiusa, basta
        break
c.show()
```

![L'istogramma alla fine della presa dati](img/manual-9-histogram.png)

- **`c.update(0.05)`** mostra la canvas com'è in quel momento e lascia alla finestra 0,05 s per rispondere. Senza questo passaggio il ciclo occupa tutto il tempo, e la finestra resta vuota fino alla fine.
- **Restituisce `False`** quando chiudi la finestra: con `break` il programma si ferma.
- **`c.show()`** alla fine tiene aperta la finestra finché non la chiudi tu.
- **In Jupyter** la figura si aggiorna sotto la cella, e resta l'ultima. `update` restituisce sempre `True`: per fermarti prima usa il pulsante ■.

## Un'animazione da salvare

Se i fotogrammi sono noti in anticipo, `animate` li prepara tutti e li può salvare in una GIF, per una lezione o una presentazione. Ecco un pendolo che si smorza, la stessa curva della scarica di un circuito RLC:

```python
t = np.linspace(0, 20, 400)
angolo = 10 * np.exp(-t / 8) * np.cos(2 * np.pi * t / 2.006)

c = Canvas("Pendolo smorzato", width=600, height=400)
c.x_title("Tempo [s]").y_title("Angolo [gradi]")
c.x_range(0, 20).y_range(-11, 11)
curva, = c.axes.plot([], [])


def fotogramma(n):
    curva.set_data(t[:n], angolo[:n])


animazione = c.animate(fotogramma, range(0, 401, 20))
animazione.save("pendolo.gif")
c.show()
```

![L'ultimo fotogramma dell'animazione](img/manual-9-pendulum.png)

| | `update` | `animate` |
|---|---|---|
| chi guida il ciclo | il tuo programma | la canvas |
| i dati | arrivano dal vivo | ci sono già tutti |
| risultato | una finestra che si aggiorna | una finestra, o una GIF |

La funzione di `animate` deve dipendere solo dal suo argomento: per mostrare e per salvare viene eseguita di nuovo dall'inizio.

## Quante volte ridisegnare

Un disegno richiede alcuni centesimi di secondo, aggiungere un evento a un istogramma molto meno. Ridisegnando a ogni evento non si andrebbe oltre qualche decina di eventi al secondo. Perciò **la frequenza dei disegni la decide l'orologio**, non il numero di eventi: da due a cinque al secondo bastano all'occhio.

## Lo schema di un monitor

Resta un problema: mentre il programma disegna non legge, e i dati possono andare persi. La soluzione è dividere il lavoro in due parti che procedono **insieme**:

- **l'acquisizione**, in un *thread* a parte, legge un dato alla volta e lo mette in una **coda**;
- **il monitor** ogni tanto svuota la coda, aggiorna l'istogramma e ridisegna.

Se un disegno è lento, i dati aspettano nella coda. Qui l'apparato è simulato, e manda circa 500 misure al secondo:

```python
import queue
import threading
import time


def acquisizione(coda):
    rng = np.random.default_rng(1)
    for _ in range(500):
        time.sleep(0.002)                     # attende il dato successivo
        coda.put(rng.normal(2.006, 0.05))


coda = queue.Queue()
lettore = threading.Thread(target=acquisizione, args=(coda,), daemon=True)
h = Histogram1D(bins=20, range=(1.8, 2.2))
c = Canvas("Monitor")
c.x_title("Periodo [s]").y_title("Misure")

lettore.start()
in_corso = True
while in_corso:
    in_corso = lettore.is_alive()             # prima di svuotare la coda
    nuove = []
    while not coda.empty():
        nuove.append(coda.get())
    if nuove:
        h.fill(nuove)
        h.Draw("HIST")
        c.title(f"{h.entries:.0f} misure")
    if not c.update(0.2):
        break
print(f"{h.entries:.0f} misure")
c.show()
```

```text
500 misure
```

![Il monitor alla fine](img/manual-9-monitor.png)

Sono arrivate tutte e 500, anche se i disegni sono stati pochi. `is_alive` va letto **prima** di svuotare la coda: altrimenti i dati arrivati nell'ultimo istante resterebbero fuori. La grafica deve restare nel programma principale: su macOS le finestre funzionano solo da lì.

## Collegare uno strumento

Con uno strumento vero cambia solo la funzione `acquisizione`; il monitor resta identico. Lo schema è questo:

```text
per sempre:
    valore = leggi dallo strumento
    scrivi valore e ora nel file      <- prima si salva
    coda.put(valore)                  <- poi si mostra
```

- **Prima si salva, poi si mostra**: se il monitor si blocca, i dati sono già al sicuro.
- **Un fenomeno troppo rapido** per essere seguito dal vivo, come un transitorio di qualche microsecondo, va registrato a blocchi dal microcontrollore e trasferito dopo.

L'[ottavo notebook](../notebooks_ita/08_animazione.ipynb) sviluppa questo schema: aggiunge al monitor la frequenza degli eventi nel tempo, mostra la lettura da una porta seriale e contiene gli stessi esempi come macro di ROOT.

## Dove andare adesso

Hai visto tutti gli strumenti principali. Per continuare:

- **I notebook** mostrano analisi complete: [la vita media del muone](../notebooks_ita/01_vita_media_muone.ipynb), [segnale su fondo](../notebooks_ita/02_segnale_su_fondo.ipynb), [il limite sull'U-boson](../notebooks_ita/03_limite_u_boson.ipynb) e [il decadimento del muone](../notebooks_ita/04_decadimento_muone.ipynb).
- **Le pagine di riferimento** spiegano ogni opzione: comincia dall'[indice](README.md).
- **Il [bignami](bignami.md)** elenca classi, metodi e argomenti in una pagina.
- **Chi conosce ROOT** trova le corrispondenze in [Per chi viene da ROOT](da-root.md).

## Riepilogo

| Per | Codice |
|---|---|
| ridisegnare mentre arrivano i dati | `c.update(0.05)` |
| fermarsi quando si chiude la finestra | `if not c.update(0.05): break` |
| preparare un'animazione | `c.animate(fotogramma, valori)` |
| salvarla come GIF | `animazione.save("file.gif")` |
| separare acquisizione e grafica | `threading.Thread`, `queue.Queue` |

Tutte le opzioni sono nella pagina [Grafici](grafici.md#grafici-che-si-aggiornano).
