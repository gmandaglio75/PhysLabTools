# Sviluppo

[Indice](README.md)

## Struttura

```text
physanalysis/physanalysis/    codice di analisi
    histogram.py, histogram2d.py, efficiency.py    istogrammi
    function.py, random.py                         funzioni e numeri casuali
    fit.py, histogram_fit.py, model.py             fit
    interval.py, statistics.py, toys.py, systematics.py    statistica
    vectors.py, phase_space.py, events.py          cinematica ed eventi
    io.py, _root.py, _draw.py                      file e disegno
physcanvas/physcanvas/        grafici
*/tests/                      test
docs/                         questa documentazione
notebooks/                    notebook didattici
```

I due pacchetti sono **indipendenti**: nessuno dei due importa l'altro al caricamento. `Draw` e `ParameterScan.from_fit` lo fanno solo quando vengono chiamati.

## Provare le modifiche

```bash
pip install -e "./physanalysis[root,odr,dev]" -e "./physcanvas[dev,html,gif,notebook]"
(cd physanalysis && python -m pytest)
(cd physcanvas && python -m pytest)
python -m pytest docs
```

GitHub esegue gli stessi controlli a ogni caricamento, su Linux, macOS e Windows e con le versioni minime delle dipendenze.

## Aggiungere una funzionalità

1. Scrivi il codice con una descrizione (*docstring*) in inglese, come nel resto del pacchetto.
2. Aggiungi il nome a `__all__`, nel modulo e in `__init__.py`.
3. Scrivi i test. Per i metodi statistici confronta con un **riferimento esterno**: una tabella pubblicata, un caso risolvibile a mano, SciPy o `iminuit`. Molti toy con valori veri noti rivelano errori che un singolo esempio nasconde.
4. Documentala nella pagina giusta, con un esempio.
5. Aumenta la versione in `pyproject.toml` e in `__init__.py`: la seconda cifra per le novità, la terza per le correzioni.

Una funzionalità vale la pena se serve in un corso o in una tesi e se si può verificare.

## Come è controllata la documentazione

`docs/test_docs.py`:

- **esegue tutti i blocchi** `python` di ogni pagina, nell'ordine, in una cartella temporanea;
- segnala classi, funzioni e metodi pubblici **non documentati**;
- controlla che i collegamenti tra file esistano.

Ogni pagina è indipendente: il primo blocco deve importare ciò che serve. Per testo da non eseguire usa `bash` o `text`.

## Nuova pagina o nuovo notebook

Per una pagina, crea il file `.md` in `docs/` e aggiungilo alla tabella in [README.md](README.md). Per un notebook, salvalo in `notebooks/` già eseguito, così si legge su GitHub con i risultati, e collegalo dal README principale.
