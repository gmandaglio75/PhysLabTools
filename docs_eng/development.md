# Development

[Index](README.md)

## Structure

```text
physanalysis/physanalysis/    analysis code
    histogram.py, histogram2d.py, efficiency.py    histograms
    graph.py                                       points with errors
    function.py, random.py                         functions and random numbers
    fit.py, histogram_fit.py, model.py             fits
    interval.py, cls.py, sidebands.py, sideband_limits.py, statistics.py, toys.py, systematics.py    statistics
    vectors.py, phase_space.py, events.py          kinematics and events
    io.py, _root.py, _draw.py                      files and drawing
physcanvas/physcanvas/        plots
*/tests/                      tests
docs_ita/                     documentation in Italian
docs_eng/                     documentation in English, source of the website
mkdocs.yml                    website configuration
notebooks_ita/, notebooks_eng/    teaching notebooks in both languages
```

The two packages are **independent**: neither imports the other when loaded. `Draw` and `ParameterScan.from_fit` do so only when they are called.

## Testing changes

```bash
pip install -e "./physanalysis[root,odr,dev]" -e "./physcanvas[dev,html,gif,notebook]"
(cd physanalysis && python -m pytest)
(cd physcanvas && python -m pytest)
python -m pytest docs_ita
```

GitHub runs the same checks at every push, on Linux, macOS and Windows and with the minimum versions of the dependencies.

## Adding a feature

1. Write the code with a docstring in English, as in the rest of the package.
2. Add the name to `__all__`, in the module and in `__init__.py`.
3. Write the tests. For statistical methods compare with an **external reference**: a published table, a case that can be solved by hand, SciPy or `iminuit`. Many toys with known true values reveal errors that a single example hides.
4. Document it in the right page, in both languages, with an example. Then regenerate the [cheat sheet](cheatsheet.md) with `python docs_ita/make_cheatsheet.py`; a new name must first be added to a section of `SECTIONS` in the script.
5. Increase the version in `pyproject.toml` and `__init__.py`: the second number for new features, the third for corrections.

A feature is worthwhile if it is useful in a course or a thesis and if it can be verified.

## How the documentation is checked

`docs_ita/test_docs.py`, for both languages:

- **runs all `python` blocks** of every page, in order, in a temporary folder;
- reports public classes, functions and methods that are **not documented**;
- checks that the links between files exist;
- checks that the cheat sheet matches the code;
- checks that each page has a translation with the same sections and examples, and that the notebooks in the two languages have the same cells and numerical results.

Each page is independent: its first block must import what it needs. For text that must not be run, use `bash` or `text`.

### The manual

The figures of the manual (`manual-*.md`, in `img/`) and the printed results in its `text` blocks are generated from its examples. After changing an example, or the code it uses, regenerate them with:

```bash
python docs_ita/make_manual.py
```

The script runs the blocks of each page in order. A `text` block right after a `python` block is replaced with what the latter prints; an image right after it, with the path `img/name.png`, is the figure it draws. Images that no page uses any more are deleted.

### The PDF

To read the documentation offline, `make_pdf.py` collects it in one PDF per language, in `dist/`: introduction, manual, reference pages and cheat sheet, with a table of contents and links between pages. It requires `fpdf2`.

```bash
pip install fpdf2
python docs_ita/make_pdf.py                  # both languages
python docs_ita/make_pdf.py eng --manual     # only the manual, in English
```

The script reads the pages in the order of the index (`README.md`) and handles the constructs used in the documentation: headings, paragraphs, lists, quotes, tables, code and images. A new construct must be added there too; `test_docs.py` checks that the PDFs can be built. The website publishes the PDFs in `pdf/`, regenerated with every push to `main`.

## Website

The website is built from `docs_eng/` with MkDocs, and updated at every push to `main`. To see it on your computer:

```bash
pip install -r docs_eng/requirements.txt
mkdocs serve
```

## New page or new notebook

For a page, create the `.md` file in `docs_ita/` and its translation in `docs_eng/`, add them to the table in both `README.md` files, to the menu in `mkdocs.yml` and to the list of translations in `docs_ita/test_docs.py`. For a notebook, save it in `notebooks_ita/` and its translation in `notebooks_eng/`, already executed, so that they can be read on GitHub with their results. Add the pair to the list in `docs_ita/test_docs.py` and link them from the main README.

## Publishing on PyPI

Both packages are published on PyPI by the `.github/workflows/publish.yml` workflow, with no password: PyPI trusts the workflow ("trusted publishing"). To publish a version:

1. update the version in `pyproject.toml` and in the other places listed in "Adding a feature", then push everything to `main`;
2. create and push the tag, which must carry the same version as `pyproject.toml`:

```bash
git tag physanalysis-v0.12.1
git push origin physanalysis-v0.12.1
```

The workflow runs the tests, builds the package, checks it and publishes it. A published version cannot be replaced: a mistake is fixed with a new version. For a trial, on GitHub, under Actions > Publish > Run workflow, a package can be published on TestPyPI.

The first time, once only:

| Where | What |
|---|---|
| pypi.org and test.pypi.org | an account with two-factor authentication |
| pypi.org, Publishing | a "pending publisher" for `physanalysis` and one for `physcanvas`: owner `gmandaglio75`, repository `PhysLabTools`, workflow `publish.yml`, environment `pypi` |
| test.pypi.org, Publishing | the same two, with environment `testpypi` |
| GitHub, Settings > Environments | the `pypi` and `testpypi` environments |
