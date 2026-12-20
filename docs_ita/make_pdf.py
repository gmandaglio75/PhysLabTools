"""Writes the documentation as one PDF per language, to read it offline.

    python docs_ita/make_pdf.py                  # both languages, in dist/
    python docs_ita/make_pdf.py ita              # only Italian
    python docs_ita/make_pdf.py eng --manual     # only the manual, in English

The PDF holds the introduction, the step-by-step manual, the reference pages
and the cheat sheet, in the order of the index (README.md), with a table of
contents, bookmarks and working links between pages. The notes for
contributors are left out.

Requires fpdf2 (``pip install fpdf2``); the fonts are those of Matplotlib.
"""
import argparse
import datetime
import re
import sys
import unicodedata
from pathlib import Path

import matplotlib
from fpdf import FPDF, FontFace
from PIL import Image

ROOT = Path(__file__).parent.parent
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
GITHUB = "https://github.com/gmandaglio75/PhysLabTools/blob/main/"
SITE = "https://gmandaglio75.github.io/PhysLabTools/"

TEXT = {
    "ita": {
        "folder": "docs_ita",
        "title": "Documentazione",
        "subtitle": "Analisi dei dati e grafici in stile ROOT, in Python, per la fisica",
        "contents": "Indice",
        "manual": "Manuale passo passo",
        "reference": "Riferimento",
        "skip": {"sviluppo.md"},
        "nav": ("[Indice]",),
        "date": "{d.day} {month} {d.year}",
        "months": ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio",
                   "agosto", "settembre", "ottobre", "novembre", "dicembre"],
        "page": "Pagina",
    },
    "eng": {
        "folder": "docs_eng",
        "title": "Documentation",
        "subtitle": "Data analysis and ROOT-inspired plotting in Python for physics",
        "contents": "Contents",
        "manual": "Step-by-step manual",
        "reference": "Reference",
        "skip": {"development.md"},
        "nav": ("[Index]",),
        "date": "{month} {d.day}, {d.year}",
        "months": ["January", "February", "March", "April", "May", "June", "July",
                   "August", "September", "October", "November", "December"],
        "page": "Page",
    },
}

BLUE = (40, 60, 130)
GRAY = (110, 110, 110)
CODE_BACKGROUND = (243, 244, 247)
CODE_COLOR = (150, 30, 60)
LINK_COLOR = (30, 80, 170)
INLINE = re.compile(r"`[^`]+`|\*\*.+?\*\*|(?<![\w*])\*[^*\s][^*]*?\*(?![\w*])|\[[^\]]+\]\([^)]+\)")


def slug(text):
    """Anchor of a heading, as Python-Markdown and MkDocs write it."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[-\s]+", "-", text)


def plain(text):
    """Text of inline Markdown, without its marks."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text.replace("`", "").replace("**", "")


def version(package):
    toml = (ROOT / package / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "([^"]+)"', toml, re.MULTILINE).group(1)


def pages(language, manual_only):
    """The pages of the index, in its order: (part, path)."""
    text = TEXT[language]
    folder = ROOT / text["folder"]
    index = (folder / "README.md").read_text(encoding="utf-8")
    names = []
    for name in re.findall(r"\]\(([\w-]+\.md)\)", index):
        if name not in names and name not in text["skip"]:
            names.append(name)
    manual = [n for n in names if n.startswith("manual")]
    reference = [n for n in names if not n.startswith("manual")]
    if manual_only:
        return [(text["manual"], folder / n) for n in manual]
    return ([(None, folder / "README.md")] + [(text["manual"], folder / n) for n in manual]
            + [(text["reference"], folder / n) for n in reference])


def blocks(markdown):
    """Split a page into blocks: (kind, content)."""
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("```"):
            end = lines.index("```", i + 1)
            yield "code", "\n".join(lines[i + 1:end])
            i = end + 1
        elif re.match(r"#{1,6} ", line):
            level = len(line) - len(line.lstrip("#"))
            yield f"h{level}", line[level + 1:].strip()
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip()[1:-1])]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append([c.replace("\\|", "|") for c in cells])
                i += 1
            yield "table", rows
        elif re.match(r"!\[[^\]]*\]\([^)]+\)\s*$", line):
            yield "image", re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line).groups()
            i += 1
        elif line.startswith(">"):
            quote = []
            while i < len(lines) and lines[i].startswith(">"):
                quote.append(lines[i][1:].strip())
                i += 1
            yield "quote", " ".join(quote)
        elif re.match(r"(- |\d+\. )", line):
            items = []
            while i < len(lines) and (re.match(r"(- |\d+\. )", lines[i])
                                      or (lines[i].startswith("  ") and items)):
                if lines[i].startswith("  "):
                    items[-1][1] += " " + lines[i].strip()
                else:
                    marker, rest = lines[i].split(" ", 1)
                    items.append([marker, rest])
                i += 1
            yield "list", items
        else:
            paragraph = []
            while (i < len(lines) and lines[i].strip()
                   and not re.match(r"(```|#{1,6} |\||>|- |\d+\. |!\[)", lines[i])):
                paragraph.append(lines[i].strip())
                i += 1
            yield "paragraph", " ".join(paragraph)


class Document(FPDF):
    def __init__(self, language):
        super().__init__(format="A4")
        self.text = TEXT[language]
        self.language = language
        self.set_margins(20, 18, 20)
        self.set_auto_page_break(True, margin=18)
        for style, name in (("", "DejaVuSans"), ("B", "DejaVuSans-Bold"),
                            ("I", "DejaVuSans-Oblique"), ("BI", "DejaVuSans-BoldOblique")):
            self.add_font("sans", style, FONTS / f"{name}.ttf")
        self.add_font("mono", "", FONTS / "DejaVuSansMono.ttf")
        self.add_font("mono", "B", FONTS / "DejaVuSansMono-Bold.ttf")
        self.set_font("sans", size=10)
        self.part = ""
        self.anchors = {}        # (file, anchor) -> internal link
        self.known = set()       # (file, anchor) of every heading in the document
        self.folder = None

    # --- page decorations ---------------------------------------------------

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("sans", size=7.5)
        self.set_text_color(*GRAY)
        self.cell(0, 4, f"PhysLabTools · {self.text['title']}", align="L")
        self.set_x(self.l_margin)
        self.cell(0, 4, self.part, align="R")
        self.ln(9)
        self.set_text_color(0)

    def footer(self):
        if self.page_no() == 1:
            return
        self.set_y(-12)
        self.set_font("sans", size=7.5)
        self.set_text_color(*GRAY)
        self.cell(0, 4, str(self.page_no()), align="C")
        self.set_text_color(0)

    def cover(self):
        self.add_page()
        self.set_y(90)
        self.set_font("sans", "B", 30)
        self.set_text_color(*BLUE)
        self.cell(0, 14, "PhysLabTools", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("sans", "", 16)
        self.cell(0, 10, self.text["title"], align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(6)
        self.set_text_color(0)
        self.set_font("sans", "", 11)
        self.multi_cell(0, 6, self.text["subtitle"], align="C")
        self.ln(30)
        self.set_font("sans", "", 10)
        self.set_text_color(*GRAY)
        today = datetime.date.today()
        date = self.text["date"].format(d=today, month=self.text["months"][today.month - 1])
        for line in (f"physanalysis {version('physanalysis')} · physcanvas {version('physcanvas')}",
                     date):
            self.cell(0, 6, line, align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(*LINK_COLOR)
        self.cell(0, 6, SITE, align="C", link=SITE, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)

    def contents(self, outline):
        self.part = self.text["contents"]
        self.set_xy(self.l_margin, self.t_margin + 9)
        self.set_font("sans", "B", 18)
        self.set_text_color(*BLUE)
        self.cell(0, 12, self.text["contents"], new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)
        self.ln(2)
        for section in outline:
            if section.level > 1:
                continue
            if section.level == 0 and section.name in (self.text["manual"], self.text["reference"]):
                self.ln(3)
                self.set_font("sans", "B", 11)
                self.set_text_color(*BLUE)
                self.cell(0, 7, section.name, new_x="LMARGIN", new_y="NEXT")
                self.set_text_color(0)
                continue
            bold = section.level == 0
            self.set_font("sans", "B" if bold else "", 9.5 if bold else 8.5)
            indent = 2 if bold else 8
            link = self.add_link(page=section.page_number)
            self.set_x(self.l_margin + indent)
            width = self.epw - indent - 10
            name = section.name
            while self.get_string_width(name) > width - 4:
                name = name[:-2] + "…"
            dots = "." * int((width - self.get_string_width(name)) / self.get_string_width("."))
            self.set_text_color(*(GRAY if not bold else (0, 0, 0)))
            self.cell(width, 5 if bold else 4.5, f"{name} {dots}", link=link)
            self.set_text_color(0)
            self.cell(10, 5 if bold else 4.5, str(section.page_number), align="R", link=link,
                      new_x="LMARGIN", new_y="NEXT")

    # --- links --------------------------------------------------------------

    def anchor(self, key):
        if key not in self.anchors:
            self.anchors[key] = self.add_link()
        return self.anchors[key]

    def target(self, url):
        """Where a link of the Markdown goes in the PDF."""
        if url.startswith(("http://", "https://")):
            return url
        if url.startswith("../notebooks_"):
            return GITHUB + url[3:]
        name, _, fragment = url.partition("#")
        name = name or self.page_name
        if (name, slug(fragment) if fragment else "") in self.known:
            return self.anchor((name, slug(fragment) if fragment else ""))
        if (name, "") in self.known:
            return self.anchor((name, ""))
        return None                 # a page that is not in the PDF

    # --- text ---------------------------------------------------------------

    def inline(self, text, size=10, height=5, style=""):
        """Write a paragraph of inline Markdown, flowing within the margins."""
        position = 0
        for match in INLINE.finditer(text):
            self.words(text[position:match.start()], size, height, style)
            token = match.group()
            if token.startswith("`"):
                self.set_font("mono", "B" if "B" in style else "", size * 0.9)
                self.set_text_color(*CODE_COLOR)
                self.keep_together(token[1:-1], height)
                self.write(height, token[1:-1])
                self.set_text_color(0)
            elif token.startswith("**"):
                self.inline(token[2:-2], size, height, style + "B" if "B" not in style else style)
            elif token.startswith("["):
                label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token).groups()
                link = self.target(url)
                self.set_font("sans", style, size)
                if link is None:
                    self.write(height, plain(label))
                else:
                    self.set_text_color(*LINK_COLOR)
                    self.keep_together(plain(label), height)
                    self.write(height, plain(label), link=link)
                    self.set_text_color(0)
            else:
                italic = "".join(sorted(set(style + "I")))
                self.inline(token[1:-1], size, height, "BI" if italic == "BI" else italic)
            position = match.end()
        self.words(text[position:], size, height, style)

    def keep_together(self, word, height):
        """Go to a new line if a word without spaces does not fit in this one."""
        first = word.split(" ", 1)[0]
        if (self.get_x() > self.l_margin + 1
                and self.get_x() + self.get_string_width(first) + 2 * self.c_margin
                > self.w - self.r_margin):
            self.ln(height)

    def words(self, text, size, height, style):
        if text:
            self.set_font("sans", style, size)
            self.write(height, text)

    def paragraph(self, text):
        self.inline(text)
        self.ln(7)

    def heading(self, level, text):
        if level == 1:
            if self.get_y() > self.t_margin + 10:        # not on an empty page
                self.add_page()
        elif self.get_y() > self.page_break_trigger - 30:
            self.add_page()
        else:
            self.ln(2 if level == 3 else 4)
        name = plain(text)
        self.set_link(self.anchor((self.page_name, slug(name))))
        if level == 1:
            self.set_link(self.anchor((self.page_name, "")))
        self.start_section(name, level=min(level - 1 + self.depth, 2), strict=False)
        size = {1: 18, 2: 13, 3: 11}.get(level, 10)
        self.set_font("sans", "B", size)
        self.set_text_color(*BLUE)
        self.multi_cell(0, size * 0.5, name, align="L", new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)
        self.ln(3 if level == 1 else 1.5)

    def code(self, text):
        self.set_font("mono", "", 7.6)
        self.set_fill_color(*CODE_BACKGROUND)
        self.multi_cell(0, 3.6, text, fill=True, align="L", padding=(1.8, 2.5),
                        new_x="LMARGIN", new_y="NEXT")
        self.ln(3)

    def items(self, items):
        left = self.l_margin
        for marker, text in items:
            self.set_x(left + 2)
            self.set_font("sans", "", 10)
            self.write(5, "•" if marker == "-" else marker)
            self.set_left_margin(left + 7)
            self.set_x(left + 7)
            self.inline(text)
            self.set_left_margin(left)
            self.ln(6)
        self.ln(1.5)

    def quote(self, text):
        left, top, page = self.l_margin, self.get_y(), self.page_no()
        self.set_left_margin(left + 5)
        self.set_x(left + 5)
        self.inline(text, size=9.5, style="I")
        self.ln(5)
        if self.page_no() == page:
            self.set_draw_color(*BLUE)
            self.set_line_width(0.8)
            self.line(left + 1.5, top, left + 1.5, self.get_y())
            self.set_line_width(0.2)
            self.set_draw_color(0)
        self.set_left_margin(left)
        self.ln(3)

    def table_block(self, rows):
        columns = max(len(row) for row in rows)
        rows = [row + [""] * (columns - len(row)) for row in rows]
        lengths = [max(len(plain(row[c])) for row in rows) for c in range(columns)]
        widths = [min(max(n, 6), 60) ** 0.8 for n in lengths]
        code_only = [all(re.fullmatch(r"`[^`]+`(, `[^`]+`)*", r[c]) or not r[c] for r in rows[1:])
                     for c in range(columns)]
        self.set_font("sans", "", 8.5)
        self.set_draw_color(200)
        with self.table(col_widths=widths, text_align="LEFT", line_height=4.4,
                        borders_layout="HORIZONTAL_LINES", padding=1.2,
                        headings_style=FontFace(emphasis="BOLD", color=BLUE,
                                                fill_color=(232, 236, 246))) as table:
            for number, row in enumerate(rows):
                cells = table.row()
                for c, text in enumerate(row):
                    if number and code_only[c]:
                        cells.cell(plain(text), style=FontFace(family="mono", size_pt=7.8,
                                                               color=CODE_COLOR))
                    else:
                        cells.cell(plain(text))
        self.set_draw_color(0)
        self.ln(4)

    def image_block(self, caption, source):
        path = self.folder / source
        with Image.open(path) as image:
            width, height = image.size
        w = min(125, self.epw)
        h = w * height / width
        if self.get_y() + h + 8 > self.page_break_trigger:
            self.add_page()
        self.image(path, x=(self.w - w) / 2, w=w, alt_text=caption)
        self.set_font("sans", "I", 8.5)
        self.set_text_color(*GRAY)
        self.multi_cell(0, 4.5, caption, align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)
        self.ln(4)

    # --- pages --------------------------------------------------------------

    def page_blocks(self, path):
        """The blocks of a page, without what makes sense only on the web."""
        content = list(blocks(path.read_text(encoding="utf-8")))
        result, skip_section = [], False
        for kind, value in content:
            if kind == "paragraph" and value.startswith(self.text["nav"]):
                continue                                    # links to the other pages
            if path.name == "README.md":
                if kind == "h2":
                    section = next((v for k, v in content[content.index((kind, value)) + 1:]
                                    if k != "paragraph"), None)
                    skip_section = (isinstance(section, list)
                                    and all(re.match(r"\[.*\]\([\w-]+\.md\)", r[0])
                                            for r in section[1:]))
                if skip_section:
                    continue                                # the list of pages
            result.append((kind, value))
        return result

    def contents_pages(self, parts):
        """Pages taken by the table of contents, which lists parts, pages and,
        for the introduction, its sections."""
        height = 14 + 10 * len({part for part, _ in parts if part is not None})
        for part, path in parts:
            for kind, _ in self.page_blocks(path):
                if kind == "h1" or (kind == "h2" and part is None):
                    height += 5
        usable = self.page_break_trigger - self.t_margin - 9
        return max(1, -(-int(height) // int(usable)))

    def build(self, parts):
        for _, path in parts:
            for kind, value in self.page_blocks(path):
                if kind in ("h1", "h2", "h3"):
                    self.known.add((path.name, slug(plain(value))))
            self.known.add((path.name, ""))
        self.cover()
        self.add_page()                 # fpdf2 writes the contents from the current page
        self.insert_toc_placeholder(lambda pdf, outline: pdf.contents(outline),
                                    pages=self.contents_pages(parts))
        current = None
        for part, path in parts:
            self.folder, self.page_name = path.parent, path.name
            self.depth = 0 if part is None else 1
            if part != current:
                current = part
                if part is not None:
                    self.part = part
                    self.start_section(part, level=0)
            for kind, value in self.page_blocks(path):
                if kind.startswith("h"):
                    self.heading(int(kind[1]), value)
                else:
                    getattr(self, {"paragraph": "paragraph", "code": "code", "list": "items",
                                   "quote": "quote", "table": "table_block",
                                   "image": "image_block"}[kind])(*(
                                       value if kind == "image" else (value,)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Without choices: before Python 3.12 they reject an empty list
    parser.add_argument("languages", nargs="*", help="ita, eng or both (default)")
    parser.add_argument("--manual", action="store_true", help="only the step-by-step manual")
    parser.add_argument("--output", type=Path, default=ROOT / "dist", help="folder of the PDFs")
    args = parser.parse_args(argv)
    for language in args.languages:
        if language not in TEXT:
            parser.error(f"unknown language {language!r}: choose from ita, eng")
    args.output.mkdir(parents=True, exist_ok=True)
    for language in args.languages or ["ita", "eng"]:
        document = Document(language)
        document.set_title(f"PhysLabTools · {TEXT[language]['title']}")
        document.set_author("PhysLabTools")
        document.set_lang("it" if language == "ita" else "en")
        document.build(pages(language, args.manual))
        name = f"PhysLabTools-{'manuale' if language == 'ita' else 'manual'}" if args.manual \
            else "PhysLabTools"
        target = args.output / f"{name}-{language}.pdf"
        document.output(target)
        print(f"{target}: {document.pages_count} pages")


if __name__ == "__main__":
    sys.exit(main())
