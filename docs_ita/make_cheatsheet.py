"""Writes the cheat sheet of both packages, in both languages, from the code.

Run it after changing a public name or a signature:

    python docs_ita/make_cheatsheet.py

``test_docs.py`` fails while the pages are out of date.
"""
import ast
import inspect
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT / "physanalysis"), str(ROOT / "physcanvas")]

import physanalysis  # noqa: E402
import physanalysis.io  # noqa: E402
import physcanvas  # noqa: E402
from physcanvas.drawable import Drawable  # noqa: E402

PAGES = {"docs_ita/bignami.md": "ita", "docs_eng/cheatsheet.md": "eng"}

TEXT = {
    "ita": {
        "title": "Bignami",
        "index": "Indice",
        "intro": "Classi, metodi e argomenti dei due pacchetti, generati dal codice.",
        "props": "proprietà",
        "attrs": "attributi",
        "common": "metodi comuni a tutti gli oggetti sotto e alle primitive",
    },
    "eng": {
        "title": "Cheat sheet",
        "index": "Index",
        "intro": "Classes, methods and arguments of both packages, generated from the code.",
        "props": "properties",
        "attrs": "attributes",
        "common": "methods shared by all the objects below and the primitives",
    },
}

# (Italian heading, English heading, public names)
SECTIONS = {
    physanalysis: [
        ("Istogrammi", "Histograms", [
            "Histogram1D", "Histogram2D", "HistogramOperations", "Efficiency", "EfficiencyFit",
            "poisson_interval", "binomial_interval"]),
        ("Punti sperimentali", "Measured points", ["Graph1D", "GraphFit"]),
        ("Funzioni e numeri casuali", "Functions and random numbers", [
            "Function1D", "FunctionType", "gaus", "expo", "pol", "pol0", "pol1",
            "pol2", "pol3", "expo_pol", "breit_wigner", "relativistic_breit_wigner", "crystal_ball", "sigmoid", "GetRandom", "GetRandom2D"]),
        ("Fit", "Fits", [
            "HistogramFit", "Fit", "UnbinnedFit", "FitStatistics",
            "CompositeModel", "ScaledModel"]),
        ("Picchi", "Peaks", ["PeakSearch", "PeakFit", "snip"]),
        ("Statistica", "Statistics", [
            "SidebandFit", "sideband_scan", "SidebandScan",
            "sideband_limits", "SidebandLimits", "GlobalPValue",
            "feldman_cousins", "cls_limit", "cls_test", "CLsLimit", "CLsResult",
            "delta_nll_scan", "profile_likelihood_interval", "profile_interval_from_fit",
            "likelihood_ratio_test", "ToyStudy", "ToyResult", "SystematicBand",
            "SystematicVariation", "MorphedTemplate"]),
        ("Cinematica", "Kinematics", [
            "LorentzVector", "four_vector", "spatial", "momentum", "momentum2",
            "minkowski_dot", "mass", "mass2", "beta", "gamma", "boost",
            "boost_to_rest", "invariant_mass", "invariant_mass2", "pt", "phi",
            "theta", "eta", "rapidity", "delta_phi", "delta_r", "transverse_mass",
            "GenPhaseSpace", "Events"]),
        ("File", "Files", [
            "save_histogram", "load_histogram", "save_histogram2d", "load_histogram2d"]),
    ],
    physcanvas: [
        ("Canvas", "Canvas", ["Canvas", "CanvasSplit", "fit_figure", "active_canvas", "set_interactive"]),
        ("Oggetti da disegnare", "Drawable objects", [
            "HistPlot", "Hist2DPlot", "HistStack", "Graph", "GraphErrors", "Function",
            "Function2D", "ConfidenceBand", "EffPlot", "SystematicBandPlot",
            "ScanPlot", "ParameterScan", "PullPlot", "StatsBox"]),
        ("Primitive", "Primitives", ["Line", "HLine", "VLine", "Arrow", "Box", "Band", "Text"]),
        ("Stile e legenda", "Style and legend", [
            "Style", "set_style", "style_preset", "available_styles", "Palette", "Legend"]),
        ("Esportazione e animazioni", "Export and animations", [
            "export_html", "export_svg", "export_multi", "ScanAnimation", "HistWidget"]),
    ],
}

# Called by the plotting code, not by users
INTERNAL = {
    "draw", "matplotlib_kwargs", "resolved_line_color", "resolved_marker_color",
    "resolved_fill_color", "resolved_fill_alpha", "resolved_error_color",
}


def signature(obj, *, drop_self=False):
    """Arguments with their defaults, without type hints."""
    parameters = list(inspect.signature(obj).parameters.values())
    if drop_self and parameters and parameters[0].name in ("self", "cls"):
        parameters = parameters[1:]
    parameters = [p.replace(annotation=inspect.Parameter.empty)
                  for p in parameters if not p.name.startswith("_")]
    return str(inspect.Signature(parameters))


def instance_attributes(cls):
    """Public names assigned as ``self.name = ...`` in the class body."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(cls)))
    except (OSError, TypeError):
        return []
    names = []
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else [])
        for target in targets:
            if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                    and target.value.id == "self" and not target.attr.startswith("_")
                    and target.attr not in names):
                names.append(target.attr)
    return names


def own_classes(cls):
    """The class and its bases from the two packages, bases first.

    Drawable is listed once, at the top of the drawable objects.
    """
    return [k for k in reversed(cls.__mro__)
            if k.__module__.split(".")[0] in ("physanalysis", "physcanvas")
            and (k is cls or k is not Drawable)]


def describe_class(name, cls, text):
    fields = getattr(cls, "__dataclass_fields__", {})
    members = {}  # a subclass replaces what its bases define, in their place
    for klass in own_classes(cls):
        members.update(vars(klass))
    lines = [f"{name}{signature(cls)}"]
    properties, attributes = [], []
    for member, value in members.items():
        if member.startswith("_") or member in INTERNAL:
            continue
        if isinstance(value, property):
            properties.append(member)
        elif isinstance(value, staticmethod):
            lines.append(f"    {name}.{member}{signature(value.__func__)}")
        elif isinstance(value, classmethod):
            lines.append(f"    {name}.{member}{signature(value.__func__, drop_self=True)}")
        elif callable(value):
            lines.append(f"    .{member}{signature(value, drop_self=True)}")
        elif member not in fields:
            attributes.append(member)
    if not fields:
        for klass in own_classes(cls):
            attributes += [a for a in instance_attributes(klass)
                           if a not in members and a not in attributes]
    for label, names in ((text["props"], properties), (text["attrs"], attributes)):
        if names:
            wrapped = textwrap.wrap(", ".join(names), 84)
            lines.append(f"    {label}: {wrapped[0]}")
            lines += [f"        {line}" for line in wrapped[1:]]
    return "\n".join(lines)


def join(blocks):
    """A blank line around each class, none between functions."""
    out = blocks[:1]
    for previous, block in zip(blocks, blocks[1:]):
        out.append(("\n\n" if "\n" in previous + block else "\n") + block)
    return "".join(out)


def page(language):
    text = TEXT[language]
    out = [f"# {text['title']}", "", f"[{text['index']}](README.md)", "", text["intro"], ""]
    for module, sections in SECTIONS.items():
        exported = {n for n in module.__all__ if not n.startswith("__")}
        listed = [n for *_, names in sections for n in names]
        missing = exported - set(listed)
        assert not missing, f"Add to SECTIONS in {Path(__file__).name}: {sorted(missing)}"
        out += [f"## {module.__name__}", ""]
        for italian, english, names in sections:
            out += [f"### {italian if language == 'ita' else english}", "", "```text"]
            blocks = []
            if "HistPlot" in names:
                blocks.append(f"# {text['common']}\n" + describe_class("Drawable", Drawable, text))
            for name in names:
                obj = getattr(module, name)
                blocks.append(describe_class(name, obj, text) if inspect.isclass(obj)
                              else f"{name}{signature(obj)}")
            out += [join(blocks), "```", ""]
    return "\n".join(out)


def main():
    for path, language in PAGES.items():
        (ROOT / path).write_text(page(language), encoding="utf-8")
        print("written", path)


if __name__ == "__main__":
    main()
