# Sviluppo

[Indice](README.md)

## Struttura

```text
physanalysis/physanalysis/    codice di analisi
    histogram.py, histogram2d.py, efficiency.py    istogrammi
    graph.py                                       punti con errori
    function.py, random.py                         funzioni e numeri casuali
    fit.py, histogram_fit.py, model.py             fit
    interval.py, cls.py, sidebands.py, sideband_limits.py, statistics.py, toys.py, systematics.py    statistica
    vectors.py, phase_space.py, events.py          cinematica ed eventi
    io.py, _root.py, _draw.py                      file e disegno
physcanvas/physcanvas/        grafici
*/tests/                      test
docs_ita/                     documentazione in italiano
docs_eng/                     documentazione in inglese, da cui nasce il sito
mkdocs.yml                    configurazione del sito
notebooks_ita/, notebooks_eng/    notebook didattici nelle due lingue
```

I due pacchetti sono **indipendenti**: nessuno dei due importa l'altro al caricamento. `Draw` e `ParameterScan.from_fit` lo fanno solo quando vengono chiamati.

## Provare le modifiche

```bash
pip install -e "./physanalysis[root,odr,dev]" -e "./physcanvas[dev,html,gif,notebook]"
(cd physanalysis && python -m pytest)
(cd physcanvas && python -m pytest)
python -m pytest docs_ita
```

GitHub esegue gli stessi controlli a ogni caricamento, su Linux, macOS e Windows e con le versioni minime delle dipendenze.

## Aggiungere una funzionalità

1. Scrivi il codice con una descrizione (*docstring*) in inglese, come nel resto del pacchetto.
2. Aggiungi il nome a `__all__`, nel modulo e in `__init__.py`.
3. Scrivi i test. Per i metodi statistici confronta con un **riferimento esterno**: una tabella pubblicata, un caso risolvibile a mano, SciPy o `iminuit`. Molti toy con valori veri noti rivelano errori che un singolo esempio nasconde.
4. Documentala nella pagina giusta, nelle due lingue, con un esempio. Poi rigenera il [bignami](bignami.md) con `python docs_ita/make_cheatsheet.py`; un nome nuovo va prima aggiunto a una sezione di `SECTIONS` nello script.
5. Aumenta la versione in `pyproject.toml` e in `__init__.py`: la seconda cifra per le novità, la terza per le correzioni.

Una funzionalità vale la pena se serve in un corso o in una tesi e se si può verificare.

## Come è controllata la documentazione

`docs_ita/test_docs.py`, per entrambe le lingue:

- **esegue tutti i blocchi** `python` di ogni pagina, nell'ordine, in una cartella temporanea;
- segnala classi, funzioni e metodi pubblici **non documentati**;
- controlla che i collegamenti tra file esistano;
- controlla che il bignami corrisponda al codice;
- controlla che ogni pagina abbia una traduzione con le stesse sezioni e gli stessi esempi, e che i notebook nelle due lingue abbiano le stesse celle e gli stessi risultati numerici.

Ogni pagina è indipendente: il primo blocco deve importare ciò che serve. Per testo da non eseguire usa `bash` o `text`.

### Il manuale

Le figure del manuale (`manuale-*.md`, in `img/`) e i risultati stampati nei suoi blocchi `text` sono generati dagli esempi. Dopo aver cambiato un esempio, o il codice che usa, rigenerali con:

```bash
python docs_ita/make_manual.py
```

Lo script esegue i blocchi di ogni pagina in ordine. Un blocco `text` subito dopo un blocco `python` viene sostituito da ciò che quest'ultimo stampa; un'immagine subito dopo, con il percorso `img/nome.png`, è la figura che disegna. Le immagini che nessuna pagina usa più vengono cancellate.

### Il PDF

Per leggere la documentazione senza connessione, `make_pdf.py` la raccoglie in un PDF per lingua, in `dist/`: introduzione, manuale, pagine di riferimento e bignami, con indice e collegamenti tra le pagine. Richiede `fpdf2`.

```bash
pip install fpdf2
python docs_ita/make_pdf.py                  # le due lingue
python docs_ita/make_pdf.py eng --manual     # solo il manuale, in inglese
```

Lo script legge le pagine nell'ordine dell'indice (`README.md`) e gestisce i costrutti usati nella documentazione: titoli, paragrafi, elenchi, citazioni, tabelle, codice e immagini. Un costrutto nuovo va aggiunto anche lì; `test_docs.py` controlla che i PDF si possano creare. Il sito pubblica i PDF in `pdf/`, rigenerati a ogni caricamento su `main`.

## Sito

Il sito è in inglese: nasce da `docs_eng/` con MkDocs e si aggiorna a ogni caricamento su `main`. Per vederlo sul tuo computer:

```bash
pip install -r docs_eng/requirements.txt
mkdocs serve
```

## Nuova pagina o nuovo notebook

Per una pagina, crea il file `.md` in `docs_ita/` e la traduzione in `docs_eng/`, poi aggiungili alla tabella dei due `README.md`, al menu in `mkdocs.yml` e all'elenco delle traduzioni in `docs_ita/test_docs.py`. Per un notebook, salvalo in `notebooks_ita/` e la traduzione in `notebooks_eng/`, già eseguiti, così si leggono su GitHub con i risultati. Aggiungi la coppia all'elenco in `docs_ita/test_docs.py` e collegali dal README principale.

## Pubblicare su PyPI

I due pacchetti si pubblicano su PyPI con il workflow `.github/workflows/publish.yml`, senza password: PyPI si fida del workflow ("trusted publishing"). Per pubblicare una versione:

1. aggiorna la versione in `pyproject.toml` e nel resto dei punti elencati in "Aggiungere una funzionalità", poi carica tutto su `main`;
2. crea e carica il tag, che deve avere la stessa versione del `pyproject.toml`:

```bash
git tag physanalysis-v0.12.1
git push origin physanalysis-v0.12.1
```

Il workflow esegue i test, costruisce il pacchetto, lo controlla e lo pubblica. Una versione pubblicata non si può sostituire: un errore si corregge con una versione nuova. Per una prova, da GitHub, in Actions > Publish > Run workflow, si può pubblicare un pacchetto su TestPyPI.

La prima volta servono, una sola volta:

| Dove | Cosa |
|---|---|
| pypi.org e test.pypi.org | un account con l'autenticazione a due fattori |
| pypi.org, Publishing | un "pending publisher" per `physanalysis` e uno per `physcanvas`: proprietario `gmandaglio75`, repository `PhysLabTools`, workflow `publish.yml`, ambiente `pypi` |
| test.pypi.org, Publishing | gli stessi due, con ambiente `testpypi` |
| GitHub, Settings > Environments | gli ambienti `pypi` e `testpypi` |
