"""Typeset the scaffold labels over the author's original Illustrator artwork.

Run: python reproduce/scaffold_labels.py figures/illustrator/fig01_scaffold_terminology2.ai figures/scaffold.pdf
"""
import argparse
import io
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from publication_fonts import register_print_fonts
register_print_fonts()


def add_labels(canvas):
    """Positions are in Illustrator artboard points, measured from the lower left."""
    label = "PaperRoman"
    heading = "PaperTitle"
    dimension = "PaperItalic"
    canvas.setFillColorRGB(0.08, 0.12, 0.16)

    def write(text, x, y, size=16, font=label, centered=False):
        size *= 1.04 if font == heading else 1.07
        width = stringWidth(text, font, size)
        if centered:
            x -= width / 2
        if x < 0 or x + width > 714.24:
            raise ValueError(f"Label extends outside the original artboard: {text}")
        canvas.setFont(font, size)
        canvas.drawString(x, y, text)

    write("(a) Scaffold members and dimensions", 5, 562, 18, heading)
    write("(b) Loads", 535, 562, 18, heading)
    write("(c) Lashing connections", 11, 157, 18, heading)

    # The ends of the original blue leaders are unchanged.
    write("Standard", 5, 393)
    write("Ledger", 177, 253, centered=True)
    write("Brace", 418, 312)
    write("Transom", 404, 497)
    write("Putlog", 422, 451)
    write("Working platform", 5, 287)
    write("7.2 m × 0.6 m × 6.0 m", 10, 200, 15)

    write("Element", 210, 487, 15.5, dimension, centered=True)
    write("Ledger run", 233, 270, 15.5, dimension, centered=True)
    write("Bay", 274, 235, 15.5, dimension, centered=True)
    write("Lift", 394, 277, 15.5, dimension)
    write("X", 485, 187, 15, dimension)
    write("Y", 468, 221, 15, dimension)
    write("Z", 444, 242, 15, dimension, centered=True)

    write("Self-weight", 535, 516, 16, heading)
    write("Platform pressure", 535, 389, 16, heading)
    write("Point load", 535, 268, 16, heading)
    for text, center in (
        ("Standard–ledger", 100),
        ("Transom–ledger", 272),
        ("Brace–brace", 449),
        ("Brace–corner", 620),
    ):
        write(text, center, 12, centered=True)


def export_scaffold(source, destination):
    reader = PdfReader(source)
    page, = reader.pages
    width, height = float(page.mediabox.width), float(page.mediabox.height)
    if abs(width - 714.24) > 0.01 or abs(height - 579.278) > 0.01:
        raise ValueError("Expected the scaffold terminology Illustrator artboard.")
    contents = page.get_contents()
    art = []
    in_text = False
    for operands, operator in contents.operations:
        if operator == b"BT":
            in_text = True
        if not in_text:
            art.append((operands, operator))
        if operator == b"ET":
            in_text = False
    images = [str(args[0]) for args, op in art if op == b"Do" and str(args[0]).startswith("/Im")]
    if set(images) != {f"/Im{i}" for i in range(8)} or len(images) != 8:
        raise ValueError("The artwork should paint each of the eight source renderings once.")
    contents.operations = art
    page[NameObject("/Contents")] = contents

    stream = io.BytesIO()
    text = Canvas(stream, pagesize=(width, height), invariant=True)
    add_labels(text)
    text.showPage()
    text.save()
    stream.seek(0)
    page.merge_page(PdfReader(stream).pages[0])
    writer = PdfWriter()
    writer.add_page(page)
    with Path(destination).open("wb") as output:
        writer.write(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export_scaffold(args.source, args.destination)
