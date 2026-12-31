"""Checks the documentation in both languages.

Examples must run, public names must be documented, links must work and every
page must have a translation with the same structure.
"""
import inspect
import json
import re
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

import physanalysis
import physanalysis.io
import physcanvas
from make_cheatsheet import PAGES as CHEATSHEETS, page as cheatsheet

ROOT = Path(__file__).parent.parent
FOLDERS = [ROOT / "docs_ita", ROOT / "docs_eng"]  # Italian, English
PAGES = [page for folder in FOLDERS for page in sorted(folder.glob("*.md"))]
TRANSLATIONS = {
    "README.md": "README.md",
    "istogrammi.md": "histograms.md",
    "punti.md": "graphs.md",
    "funzioni.md": "functions.md",
    "fit.md": "fits.md",
    "picchi.md": "peaks.md",
    "statistica.md": "statistics.md",
    "cinematica.md": "kinematics.md",
    "file.md": "files.md",
    "grafici.md": "plots.md",
    "da-root.md": "from-root.md",
    "bignami.md": "cheatsheet.md",
    "sviluppo.md": "development.md",
    "manuale-1-primi-passi.md": "manual-1-first-steps.md",
    "manuale-2-grafici.md": "manual-2-plots.md",
    "manuale-3-misure.md": "manual-3-measurements.md",
    "manuale-4-funzioni.md": "manual-4-functions.md",
    "manuale-5-fit-istogrammi.md": "manual-5-histogram-fits.md",
    "manuale-6-statistica.md": "manual-6-statistics.md",
    "manuale-7-cinematica.md": "manual-7-kinematics.md",
    "manuale-8-file.md": "manual-8-files.md",
    "manuale-9-dal-vivo.md": "manual-9-live.md",
}
NEED_ROOT = {"file.md", "files.md", "manuale-8-file.md", "manual-8-files.md"}
NOTEBOOKS = {
    "01_vita_media_muone.ipynb": "01_muon_lifetime.ipynb",
    "02_segnale_su_fondo.ipynb": "02_signal_and_background.ipynb",
    "03_limite_u_boson.ipynb": "03_u_boson_limit.ipynb",
    "04_decadimento_muone.ipynb": "04_muon_decay.ipynb",
    "05_spettro_gamma.ipynb": "05_gamma_spectrum.ipynb",
    "06_efficienza_scintillatore.ipynb": "06_scintillator_efficiency.ipynb",
    "07_riflessione_brewster.ipynb": "07_brewster_reflection.ipynb",
    "08_animazione.ipynb": "08_animation.ipynb",
    "09_fondo_bande_laterali.ipynb": "09_sideband_background.ipynb",
}
BLOCKS = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)


def page_id(page):
    return f"{page.parent.name}/{page.name}"


def structure(page):
    """Return the heading levels, the languages of the code blocks and the table rows."""
    text = page.read_text(encoding="utf-8")
    fences = re.findall(r"^```(\w+)", text, re.MULTILINE)
    prose = re.sub(r"^```.*?^```", "", text, flags=re.DOTALL | re.MULTILINE)
    headings = re.findall(r"^(#+) ", prose, re.MULTILINE)
    return headings, fences, len(re.findall(r"^\|", prose, re.MULTILINE))


@pytest.mark.filterwarnings("ignore:.*non-interactive.*")
@pytest.mark.parametrize("page", PAGES, ids=page_id)
def test_examples_run(page, tmp_path, monkeypatch):
    if page.name in NEED_ROOT:
        pytest.importorskip("uproot")
    monkeypatch.chdir(tmp_path)
    text = page.read_text(encoding="utf-8")
    namespace = {"__name__": "example"}
    for block in BLOCKS.finditer(text):
        # Blank lines keep the line numbers of the page in error messages
        offset = "\n" * text[: block.start(1)].count("\n")
        exec(compile(offset + block.group(1), str(page), "exec"), namespace)
    matplotlib.pyplot.close("all")


def public_names():
    for module in (physanalysis, physanalysis.io, physcanvas):
        for name in module.__all__:
            if name.startswith("__"):
                continue
            yield name
            item = getattr(module, name)
            if inspect.isclass(item):
                for method in vars(item):
                    if not method.startswith("_"):
                        yield f"{name}.{method}"


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda folder: folder.name)
def test_every_public_name_is_documented(folder):
    # The cheat sheet lists every name by construction: the other pages must explain them
    text = "\n".join(page.read_text(encoding="utf-8") for page in folder.glob("*.md")
                     if page.name not in ("bignami.md", "cheatsheet.md"))
    words = set(re.findall(r"\w+", text))
    internal = {  # used by the plotting code, not by users
        "draw", "matplotlib_kwargs", "entries", "resolved_line_color",
        "resolved_marker_color", "resolved_fill_color", "resolved_fill_alpha",
        "resolved_error_color",
    }
    missing = sorted({
        name for name in public_names()
        if name.split(".")[-1] not in words | internal
    })
    assert not missing, f"Not documented in {folder.name}/: {missing}"


@pytest.mark.parametrize("path, language", CHEATSHEETS.items(), ids=CHEATSHEETS)
def test_cheatsheet_is_up_to_date(path, language):
    assert (ROOT / path).read_text(encoding="utf-8") == cheatsheet(language), (
        "Run python docs_ita/make_cheatsheet.py")


def test_pdf_is_built(tmp_path):
    pytest.importorskip("fpdf")
    import make_pdf

    make_pdf.main(["--output", str(tmp_path)])
    make_pdf.main(["ita", "--manual", "--output", str(tmp_path)])
    for name in ("PhysLabTools-ita.pdf", "PhysLabTools-eng.pdf", "PhysLabTools-manuale-ita.pdf"):
        assert (tmp_path / name).read_bytes().startswith(b"%PDF")


@pytest.mark.parametrize("page", PAGES, ids=page_id)
def test_links_exist(page):
    for target in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
        if not target.startswith(("http", "#")):
            assert (page.parent / target.split("#")[0]).exists(), target


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda folder: folder.name)
def test_every_page_is_in_the_index(folder):
    index = (folder / "README.md").read_text(encoding="utf-8")
    pages = {page.name for page in folder.glob("*.md")} - {"README.md"}
    assert not {page for page in pages if f"({page})" not in index}


def test_every_page_is_translated():
    italian, english = ({page.name for page in folder.glob("*.md")} for folder in FOLDERS)
    assert italian == set(TRANSLATIONS)
    assert english == set(TRANSLATIONS.values())


@pytest.mark.parametrize("italian, english", TRANSLATIONS.items(), ids=TRANSLATIONS)
def test_translations_have_the_same_structure(italian, english):
    assert structure(FOLDERS[0] / italian) == structure(FOLDERS[1] / english)


# --- notebooks ----------------------------------------------------------------

def notebook_contents(path):
    """Type, number of figures and printed numbers of each cell."""
    contents = []
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        outputs = cell.get("outputs", [])
        printed = "".join("".join(o.get("text", [])) for o in outputs)
        printed = re.sub(r"physanalysis [\d.]+", "", printed)  # version used
        contents.append((
            cell["cell_type"],
            sum("image/png" in o.get("data", {}) for o in outputs),
            re.findall(r"\d+(?:\.\d+)?", printed),
        ))
    return contents


@pytest.mark.parametrize("italian, english", NOTEBOOKS.items(), ids=NOTEBOOKS)
def test_notebooks_match_in_both_languages(italian, english):
    pages = ROOT / "notebooks_ita" / italian, ROOT / "notebooks_eng" / english
    assert notebook_contents(pages[0]) == notebook_contents(pages[1])
    for page in pages:
        for cell in json.loads(page.read_text(encoding="utf-8"))["cells"]:
            assert not any(o["output_type"] == "error" for o in cell.get("outputs", []))
            if cell["cell_type"] == "markdown":
                for target in re.findall(r"\]\(([^)]+)\)", "".join(cell["source"])):
                    assert target.startswith("http") or (page.parent / target).exists(), target


def test_every_notebook_is_translated():
    for folder, names in (("notebooks_ita", NOTEBOOKS), ("notebooks_eng", NOTEBOOKS.values())):
        assert {page.name for page in (ROOT / folder).glob("*.ipynb")} == set(names)
