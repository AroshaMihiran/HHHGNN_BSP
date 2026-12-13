"""Export the Figure 8 drawing with editable labels at their publication baselines."""
import argparse
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import pymupdf as fitz


SVG = "{http://www.w3.org/2000/svg}"
XLINK = "{http://www.w3.org/1999/xlink}"
XML = "{http://www.w3.org/XML/1998/namespace}"
ET.register_namespace("", SVG[1:-1])
ET.register_namespace("xlink", XLINK[1:-1])


def runs(span):
    current = []
    for char in span["chars"]:
        if current:
            previous = current[-1]
            if abs(char[2][1] - previous[2][1]) > .02 or abs(char[2][0] - previous[3][2]) > 1:
                yield current
                current = []
        current.append(char)
    if current:
        yield current


def export(pdf, svg):
    with fitz.open(pdf) as doc:
        if len(doc) != 1:
            raise ValueError("Expected the single-page Figure 8 plate.")
        root = ET.fromstring(doc[0].get_svg_image(text_as_path=True))
        spans = doc[0].get_texttrace()
    glyphs = [x for x in root.iter(SVG+"use") if x.get("data-text") is not None]
    source = "".join(x.get("data-text") for x in glyphs)
    if source != "".join(chr(c[0]) for span in spans for c in span["chars"]):
        raise ValueError("PDF drawing order and glyph trace differ.")
    parents = {c:p for p in root.iter() for c in p}
    glyph_defs = {x.get(XLINK+"href")[1:] for x in glyphs}
    cursor = 0
    expected = []
    for span in spans:
        if span["wmode"] or span["dir"] != (1, 0):
            raise ValueError("Unexpected rotated text in the lashing diagram.")
        face = span["font"]
        family = "DejaVu Serif" if "DejaVu" in face else "Times New Roman"
        if family == "Times New Roman" and "TimesNewRoman" not in face:
            raise ValueError("Unknown font " + face)
        for run in runs(span):
            old = glyphs[cursor:cursor+len(run)]
            cursor += len(run)
            parent = parents[old[0]]
            start = list(parent).index(old[0])
            if list(parent)[start:start+len(old)] != old:
                raise ValueError("Non-text artwork interrupts a label.")
            first_x, first_y = run[0][2]
            attrs = {"x":f"{first_x:.6f}", "y":f"{first_y:.6f}", "font-family":family,
                     "font-size":f"{span['size']:.5f}".rstrip("0").rstrip("."),
                     "fill":old[0].get("fill", "#000000"), XML+"space":"preserve",
                     "style":"font-kerning:none; font-variant-ligatures:none; white-space:pre"}
            if "Bold" in face:
                attrs["font-weight"] = "bold"
            if "Italic" in face:
                attrs["font-style"] = "italic"
            # Preserve small explicit kerning corrections in a single editable word.
            shifts = [0]+[b[2][0]-a[3][2] for a,b in zip(run,run[1:])]
            if max(map(abs,shifts)) > .25:
                attrs["dx"] = " ".join(f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) > .02 else "0" for v in shifts)
            for character, gly in zip(run, old):
                vals = [float(q) for q in re.findall(r"-?[\d.]+", gly.get("transform"))]
                if (abs(vals[4]-character[2][0])>.01 or abs(vals[5]-character[2][1])>.01
                       or abs(vals[0]-span["size"])>.01 or gly.get("fill","#000000") != attrs["fill"]):
                    raise ValueError("A glyph changed position, size or colour.")
            text = ET.Element(SVG+"text", attrs)
            text.text = "".join(chr(c[0]) for c in run)
            text.tail = old[-1].tail
            expected.append(text.text)
            for element in old:
                parent.remove(element)
            parent.insert(start, text)
    if cursor != len(glyphs):
        raise ValueError("Some glyphs were not converted.")
    still_used = {e.get(XLINK+"href", "")[1:] for e in root.iter(SVG+"use")}
    for el in list(root.iter(SVG+"path")):
        if el.get("id") in glyph_defs-still_used:
            parents[el].remove(el)
    # Explicit point dimensions preserve the PDF artboard when opened in Illustrator.
    width,height = root.get("viewBox").split()[2:]
    root.set("width",width+"pt")
    root.set("height",height+"pt")
    ET.ElementTree(root).write(svg, encoding="utf-8", xml_declaration=True)
    saved = ET.parse(svg).getroot()
    assert [el.text for el in saved.iter(SVG+"text")] == expected
    assert not any(el.get("data-text") is not None for el in saved.iter(SVG+"use"))
    print(f"Figure 8: {len(expected)} editable labels, including four panel headings; {cursor} glyphs verified.")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("svg", type=Path)
    args=cli.parse_args()
    export(args.pdf,args.svg)
