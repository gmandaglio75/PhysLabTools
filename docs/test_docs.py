"""Checks that the documentation runs, is complete and has no broken links."""
import inspect
import re
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

import physanalysis
import physanalysis.io
import physcanvas

DOCS = Path(__file__).parent
PAGES = sorted(DOCS.glob("*.md"))
TEXT = "\n".join(page.read_text(encoding="utf-8") for page in PAGES)
BLOCKS = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)


@pytest.mark.filterwarnings("ignore:.*non-interactive.*")
@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_examples_run(page, tmp_path, monkeypatch):
    if page.name == "file.md":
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


def test_every_public_name_is_documented():
    words = set(re.findall(r"\w+", TEXT))
    internal = {  # used by the plotting code, not by users
        "draw", "matplotlib_kwargs", "entries", "resolved_line_color",
        "resolved_marker_color", "resolved_fill_color", "resolved_fill_alpha",
        "resolved_error_color",
    }
    missing = sorted({
        name for name in public_names()
        if name.split(".")[-1] not in words | internal
    })
    assert not missing, f"Not documented in docs/: {missing}"


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_links_exist(page):
    for target in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
        if not target.startswith(("http", "#")):
            assert (page.parent / target.split("#")[0]).exists(), target


def test_every_page_is_in_the_index():
    index = (DOCS / "README.md").read_text(encoding="utf-8")
    assert all(f"({page.name})" in index for page in PAGES if page.name != "README.md")
