"""Reletter the author's native Figure 2, retaining the original art and composition.

python reproduce/restore_study_overview.py figures/illustrator/Figure_2_study_overview.ai regenerated

The publication PDF preserves the original vector paths, arrows and
all seven embedded Blender renderings. The companion SVG exposes each rendering and label
as an editable object and uses a high-resolution layer for the frames and arrows.
"""
import argparse
import base64
import copy
import io
from pathlib import Path
from xml.etree import ElementTree as ET

from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import NameObject, NumberObject, RectangleObject, FloatObject, DictionaryObject, ArrayObject
import pypdfium2 as pdfium
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from publication_fonts import register_print_fonts
register_print_fonts()

SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", XLINK)
STEM = "study_overview"
TOP = 37.0
BOTTOM = 38.0
IMAGE_ROLE = {
    "Im0": "inverse-response-reconstruction",
    "Im1": "forward-predicted-response",
    "Im2": "reference-loaded-mesh",
    "Im3": "scaffold-and-building",
    "Im4": "reference-fem-response",
    "Im5": "forward-input",
    "Im6": "inverse-observed-fem",
}


def svg_el(parent, tag, **attributes):
    return ET.SubElement(parent, "{" + SVG + "}" + tag,
                         {key: str(value) for key, value in attributes.items()})


def pdf_bytes(page):
    writer = PdfWriter()
    writer.add_page(page)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def remove_old_text(page):
    content = page.get_contents()
    art = []
    in_text = False
    restyled = 0
    border = None
    for operands, op in content.operations:
        if op == b"BT":
            in_text = True
        if not in_text:
            # The four neutral strokes serve the input/output frames and the two
            # adjoining section rules. All other native stroke colours are retained.
            if op == b"RG" and tuple(map(float, operands)) == (.765, .784, .796):
                operands = [NumberObject(0) for _ in operands]
                restyled += 1
            # Reuse the two native axial shadings, clipping paths and transforms.
            if op == b"sh":
                first, last, border = {"/Sh0": ("e9f5fa", "b5d9eb", "456e82"),
                                       "/Sh1": ("f2f3f4", "c5c9cd", "626970")}[str(operands[0])]
                shading = page["/Resources"]["/Shading"][operands[0]]
                shading[NameObject("/Function")] = DictionaryObject({
                    NameObject("/FunctionType"): NumberObject(2),
                    NameObject("/Domain"): ArrayObject([NumberObject(0), NumberObject(1)]),
                    NameObject("/C0"): ArrayObject([FloatObject(v/255) for v in bytes.fromhex(first)]),
                    NameObject("/C1"): ArrayObject([FloatObject(v/255) for v in bytes.fromhex(last)]),
                    NameObject("/N"): NumberObject(1)})
            if border and op == b"RG":
                operands = [FloatObject(v/255) for v in bytes.fromhex(border)]
            if border and op == b"w":
                operands = [FloatObject(.72)]
                border = None
            art.append((operands, op))
        if op == b"ET":
            in_text = False
    if restyled != 4:
        raise ValueError("Expected four neutral frame strokes in the Illustrator master.")
    content.operations = art
    page[NameObject("/Contents")] = content
    return art


def embed_svg_image(root, image, ident, x, y, w, h):
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=7)
    obj = svg_el(root, "image", id=ident, x=x, y=y, width=w, height=h,
                 preserveAspectRatio="none")
    obj.set("{" + XLINK + "}href", "data:image/png;base64," +
            base64.b64encode(buf.getvalue()).decode("ascii"))


def svg_art(page, art, root, width, height):
    # The Illustrator master uses a scale and translation to place each RGBA image.
    # Preserve separate editable images, identical to the source and uncropped.
    positions = {}
    for index, (operands, op) in enumerate(art):
        if op == b"Do":
            matrix, transform = art[index - 1]
            assert transform == b"cm" and matrix[1] == matrix[2] == 0
            w, _, _, h, x, y = map(float, matrix)
            positions[str(operands[0])[1:]] = (x, height-y-h, w, h)
    assert set(positions) == set(IMAGE_ROLE)
    stripped = copy.copy(page)
    content = stripped.get_contents()
    content.operations = [(args, op) for args, op in art if op != b"Do"]
    stripped[NameObject("/Contents")] = content
    with pdfium.PdfDocument(pdf_bytes(stripped)) as document:
        frames = document[0].render(scale=4).to_pil().convert("RGB")
        embed_svg_image(root, frames, "original-frames-arrows-and-model-blocks",
                        0, 0, width, height)
    resources = {Path(image.name).stem: image for image in page.images}
    for key, pos in positions.items():
        embed_svg_image(root, resources[key].image.convert("RGBA"), IMAGE_ROLE[key], *pos)


def add_labels(page, svg, width, height):
    stream = io.BytesIO()
    canvas = Canvas(stream, pagesize=(width, height), invariant=True)
    # Positions below follow the native artboard, measured downwards from its top edge.
    def label(x, y, runs, size=13.0, bold=False, center=False, color="#202529"):
        # A tuple (text, subscript) gives the mathematical labels editable subscripts.
        if isinstance(runs, str):
            runs = [(runs, False)]
        is_heading = bold and runs[0][0].startswith("(")
        font = "PaperTitle" if is_heading else "PaperBold" if bold else "PaperRoman"
        size *= 1.035 if bold else 1.055
        widths = [stringWidth(text, font, size*(0.71 if sub else 1)) for text, sub in runs]
        if center:
            x -= sum(widths)/2
        if x < 0 or x + sum(widths) > width:
            raise ValueError(f"Label is outside the artboard: {runs}")
        el = svg_el(svg, "text", x=x, y=y, fill=color,
                    **{"font-family":"DejaVu Serif" if is_heading else "Times New Roman","font-size":size,
                       "font-weight":"bold" if bold else "normal"})
        canvas.setFillColor(color)
        for (text, sub), advance in zip(runs, widths):
            y1 = y + (0.21*size if sub else 0)
            fs = size * (0.71 if sub else 1)
            canvas.setFont(font, fs)
            canvas.drawString(x, height-y1, text)
            svg_el(el, "tspan", x=x, y=y1, **{"font-size":fs}).text = text
            x += advance

    def components(letters, axes):
        result = []
        for i, (letter, axis) in enumerate(zip(letters, axes)):
            if i:
                result.append((", ", False))
            result.extend([(letter, False), (axis, True)])
        return result

    def item(x, y, title, size=13.3):
        label(x, y, title, size)

    for cropped_y in (434.0, 5.4):
        y = BOTTOM + cropped_y
        canvas.saveState()
        canvas.setFillColorRGB(1, 1, 1)
        canvas.rect(1.5, y-1.3, width-2.5, 2.6, stroke=0, fill=1)
        canvas.setStrokeColorRGB(0, 0, 0)
        canvas.setLineWidth(.8)
        canvas.setDash(4, 3)
        canvas.line(2.3, y, width-1.4, y)
        canvas.restoreState()
        svg_el(svg, "rect", x=1.5, y=height-y-1.3, width=width-2.5, height=2.6, fill="white")
        svg_el(svg, "line", x1=2.3, x2=width-1.4, y1=height-y, y2=height-y,
               stroke="black", **{"stroke-width":.8, "stroke-dasharray":"4 3"})
    label(3, 56, "(a) Finite-element reference", 15.4, True)
    label(32, 204, "X", 9.8)
    label(20, 181, "Y", 9.8)
    label(3, 171, "Z", 9.8)
    label(196.8, 138, "Mesh", 10.0, center=True)
    label(361.8, 138, "Solve", 10.0, center=True)
    for yy, letter, axis in [(129,"U","x"), (140,"U","z"), (151,"R","y")]:
        label(555.6, yy, components([letter], [axis]), 10.3, center=True)
    label(93, 211, "Scaffold geometry", 12.7, center=True)
    label(281, 211, "Loaded mesh", 12.7, center=True)
    label(453, 206, "FEM deformation", 12.7, center=True)
    label(453, 221, "(separate load case)", 12.0, center=True)

    label(3, 254, "(b) Forward prediction", 15.5, True, color="#000000")
    label(298, 254, "(c) Inverse identification", 15.5, True, color="#000000")
    label(7, 290, "Inputs", 16, True)
    label(309, 290, "Inputs", 16, True)
    for y, text in [(317,"Geometry and restraints"), (337,"Member properties"),
                    (357,"Lashing stiffnesses"), (377,"Applied loads")]:
        item(134, y, text)
    item(428, 319, "Geometry and restraints")
    item(428, 343, "Observed joint motions")
    label(442, 366, components("UUR","xzy"), 14.0)

    for x, name in [(136, "Forward"), (437, "Inverse")]:
        label(x, 446, name, 16.6, True, center=True)
        label(x, 467, "model", 16.6, True, center=True)
    label(7, 528, "Predicted response", 15.3, True)
    label(309, 528, "Inverse estimates", 15.3, True)
    for y, name, variable, axis in [(564,"Horizontal", "U","x"),
                                     (587,"Vertical", "U","z"),
                                     (610,"Rotation", "R","y")]:
        item(181, y, name, 13.1)
        label(248, y, components([variable],[axis]), 13.3)
    for y, text, quantities in [
            (550,"Member rigidities","EA, EI"),
            (580,"Lashing stiffnesses",components("KKK",["Ux","Uz","Ry"])),
            (610,"Net nodal forces",components("SS","xz"))]:
        item(452, y, text, 13.2)
        label(466, y+14, quantities, 12.5)
    canvas.showPage()
    canvas.save()
    stream.seek(0)
    page.merge_page(PdfReader(stream).pages[0])


def make(source, out):
    page, = PdfReader(source).pages
    w, h = float(page.mediabox.width), float(page.mediabox.height)
    if abs(w - 572.76) > 0.01 or abs(h - 703.152) > 0.01:
        raise ValueError("Expected original study-overview Illustrator artboard.")
    art = remove_old_text(page)
    svg = ET.Element("{"+SVG+"}svg", {"width":f"{w}pt", "height":f"{h-TOP-BOTTOM}pt",
                                        "viewBox":f"0 {TOP} {w} {h-TOP-BOTTOM}"})
    svg_el(svg, "title").text = "Finite-element reference, forward prediction and inverse identification"
    svg_art(page, art, svg, w, h)
    add_labels(page, svg_el(svg,"g",id="updated-labels"), w, h)
    page.add_transformation(Transformation().translate(0, -BOTTOM))
    bounds = RectangleObject([0, 0, w, h-TOP-BOTTOM])
    for box in ("/ArtBox", "/BleedBox", "/CropBox", "/MediaBox", "/TrimBox"):
        page[NameObject(box)] = bounds
    # The native file in illustrator/ is authoritative for Illustrator editing.
    # Its private editing cache and thumbnail contain the superseded labels.
    for key in ("/PieceInfo", "/Thumb", "/LastModified"):
        page.pop(key, None)
    out.mkdir(parents=True, exist_ok=True)
    (out/(STEM+".pdf")).write_bytes(pdf_bytes(page))
    ET.ElementTree(svg).write(out/(STEM+".svg"), encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_ai", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    make(args.original_ai, args.output_dir)

