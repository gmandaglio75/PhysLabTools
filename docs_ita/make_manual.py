"""Writes the figures and the printed results of the manual, in both languages.

Run it after changing an example of the manual, or the code it uses:

    python docs_ita/make_manual.py

The script runs the ``python`` blocks of each page in order, like
``test_docs.py``. Right after a block:

- a ``text`` block is replaced with what the block prints;
- an image such as ``![...](img/name.png)`` is the figure drawn by the block:
  the last figure it created, or else the current one. It is saved in the
  ``img`` folder of the page.
"""
import contextlib
import io
import os
import re
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib._pylab_helpers import Gcf  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).parent.parent
PAGES = sorted((ROOT / "docs_ita").glob("manuale-*.md")) + sorted(
    (ROOT / "docs_eng").glob("manual-*.md"))
STEP = re.compile(
    r"^```python\n(?P<code>.*?)^```\n"
    r"(?:(?P<gap>\n*)(?P<output>```text\n.*?^```\n))?"
    r"(?:\n*!\[[^\]]*\]\((?P<image>img/[^)]+\.png)\))?",
    re.DOTALL | re.MULTILINE)
DPI = 80


def open_figures():
    return [manager.canvas.figure for manager in Gcf.get_all_fig_managers()]


def run(page):
    """Run the blocks of a page: return its new text and {image path: figure}."""
    closed = []
    close = plt.close

    def remember(fig=None):
        if isinstance(fig, Figure):
            closed.append(fig)
        elif fig == "all":
            closed.extend(open_figures())
        close(fig)

    text = page.read_text(encoding="utf-8")
    namespace = {"__name__": "example"}
    images, pieces, end = {}, [], 0
    plt.close = remember
    try:
        for step in STEP.finditer(text):
            before = {id(fig) for fig in open_figures()}
            closed.clear()
            printed = io.StringIO()
            # Blank lines keep the line numbers of the page in error messages
            offset = "\n" * text[: step.start("code")].count("\n")
            with contextlib.redirect_stdout(printed):
                exec(compile(offset + step.group("code"), str(page), "exec"), namespace)
            if step.group("output") is not None:
                pieces += [text[end:step.start("output")],
                           f"```text\n{printed.getvalue().rstrip()}\n```\n"]
                end = step.end("output")
            if step.group("image"):
                new = [fig for fig in closed + open_figures() if id(fig) not in before]
                if not new and not open_figures():
                    raise RuntimeError(f"{page.name}: no figure for {step.group('image')}")
                images[step.group("image")] = new[-1] if new else plt.gcf()
    finally:
        plt.close = close
    return "".join(pieces) + text[end:], images


def main():
    here, used = Path.cwd(), set()
    for page in PAGES:
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                text, images = run(page)
                for name, fig in images.items():
                    target = page.parent / name
                    target.parent.mkdir(exist_ok=True)
                    fig.savefig(target, dpi=DPI, bbox_inches="tight",
                                metadata={"Software": None})
                    used.add(target)
            finally:
                os.chdir(here)
                plt.close("all")
        if text != page.read_text(encoding="utf-8"):
            page.write_text(text, encoding="utf-8")
            print("updated", page.relative_to(ROOT))
        print(f"{page.relative_to(ROOT)}: {len(images)} figures")
    for folder in (ROOT / "docs_ita" / "img", ROOT / "docs_eng" / "img"):
        for image in folder.glob("manual-*.png") if folder.exists() else []:
            if image not in used:
                image.unlink()
                print("removed", image.relative_to(ROOT))


if __name__ == "__main__":
    main()
