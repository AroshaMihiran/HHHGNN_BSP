"""Verify native images, graphic paths, labels, layout, and editability of Figure 2."""
import argparse
import base64
import hashlib
import io
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image
from pypdf import PdfReader
import pypdfium2 as pdfium

from restore_study_overview import IMAGE_ROLE, TOP, BOTTOM


def verify(directory, original, preview):
    stem = directory / "study_overview"
    source = PdfReader(original).pages[0]
    final = PdfReader(stem.with_suffix(".pdf")).pages[0]
    assert abs(float(final.mediabox.height) + TOP + BOTTOM - float(source.mediabox.height)) < .002
    assert final.mediabox == final.cropbox == final.trimbox == final.artbox
    assert "/PieceInfo" not in final and not final.get("/Annots")
    initial = source.get_contents().operations
    revised = final.get_contents().operations
    rules = {b"m":[[2.3,472.],[2.3,43.4]], b"l":[[571.36,472.],[571.36,43.4]], b"S":[[],[]]}
    for op in [b"Do", b"m", b"l", b"c", b"h", b"S"]:
        before = [args for args,operator in initial if operator==op]
        after = [args for args,operator in revised if operator==op]
        assert before == after[:len(before)],op
        assert [[float(v) for v in item] for item in after[len(before):]] == rules.get(op,[]),op
    assert [args for args,op in revised if op==b"d"] == [[[4,3],0],[[4,3],0]]
    original_strokes = [tuple(map(float,args)) for args,op in initial if op == b"RG"]
    final_strokes = [tuple(map(float,args)) for args,op in revised if op == b"RG"]
    grey_frame = (.765, .784, .796)
    assert original_strokes.count(grey_frame) == 4
    assert sum(op==b"f" for args,op in revised)==sum(op==b"f" for args,op in initial)
    assert [str(args[0]) for args,op in revised if op==b"sh"]==["/Sh0","/Sh1"]
    def hexcode(values):
        return bytes(round(float(v)*255) for v in values).hex()
    for name, first, last in [("/Sh0","e9f5fa","b5d9eb"),("/Sh1","f2f3f4","c5c9cd")]:
        shading = final["/Resources"]["/Shading"][name]
        assert shading["/ShadingType"] == 2
        function = shading["/Function"]
        assert (hexcode(function["/C0"]),hexcode(function["/C1"])) == (first,last)
    strokes = [hexcode(rgb) for rgb in final_strokes]
    assert len(original_strokes)+2 == len(final_strokes)
    assert all(strokes.count(c)==1 for c in ["456e82", "626970"])
    assert strokes.count("000000") >= 6
    # Check the exact placement and raw image/alpha streams as well as counts.
    def placements(ops):
        return {str(args[0]): ops[i-1] for i, (args, op) in enumerate(ops) if op == b"Do"}
    native_positions, final_positions = placements(initial), placements(revised)
    assert native_positions.keys() == final_positions.keys()
    for key, (matrix, op) in native_positions.items():
        final_matrix, final_op = final_positions[key]
        assert op == final_op == b"cm" and all(
            abs(float(a) - float(b)) < 1e-6 for a, b in zip(matrix, final_matrix))
    original_images = source["/Resources"]["/XObject"]
    final_images = final["/Resources"]["/XObject"]
    assert set(original_images) == set(final_images) == {"/"+name for name in IMAGE_ROLE}
    for key in original_images:
        for name in (None, "/SMask"):
            a, b = original_images[key], final_images[key]
            if name is not None:
                assert (name in a) == (name in b)
                if name not in a:
                    continue
                a, b = a[name], b[name]
            assert a["/Width"] == b["/Width"] and a["/Height"] == b["/Height"]
            assert a.get_data() == b.get_data(), key

    doc = pdfium.PdfDocument(stem.with_suffix(".pdf"))
    page = doc[0]
    text = page.get_textpage().get_text_range()
    for label in ["Finite-element reference", "Forward prediction", "Inverse identification",
                  "Scaffold geometry", "separate load case","Member rigidities",
                  "Lashing stiffnesses", "Net nodal forces"]:
        assert label in text, label
    assert "0.5 kN" not in text and "28×" not in text and "M1," not in text
    ns = {"s":"http://www.w3.org/2000/svg"}
    href = "{http://www.w3.org/1999/xlink}href"
    svg = ET.parse(stem.with_suffix(".svg"))
    markers = svg.findall(".//s:rect[@class='list-marker']",ns)
    assert not markers, "The lists use plain text without square bullets."
    texts = svg.findall(".//s:text",ns)
    headings = {"(b) Forward prediction", "(c) Inverse identification"}
    black_headings = {"".join(el.itertext()) for el in texts if el.get("fill") == "#000000"}
    assert headings <= black_headings
    by_y = {int(el.attrib["y"]): el for el in texts if float(el.attrib["x"])>430}
    for row in (550,580,610):
        assert float(by_y[row+14].attrib["x"])-float(by_y[row].attrib["x"]) == 14
        assert not svg.findall(f".//s:rect[@x='443'][@y='{row-6.4}']",ns)
    # Check ink in the publication PDF itself, including the two native section rules.
    scale = 4
    rendered = page.render(scale=scale).to_pil().convert("RGB")
    # The headings are separate from the coloured models and the native illustrations.
    for left, right in ((2, 190), (297, 510)):
        box = (left*scale, int((240-TOP)*scale), right*scale, int((256-TOP)*scale))
        colours = rendered.crop(box).getcolors(maxcolors=10000)
        assert colours and any(rgb == (0,0,0) for _,rgb in colours)
        assert all(max(rgb) == min(rgb) for _,rgb in colours)
    for x, rows in [(125, (317,337,357,377)), (419, (319,343)),
                    (172, (564,587,610)), (443, (550,580,610))]:
        for row in rows:
            centre = (round((x+2)*scale), round((row-4.4-TOP)*scale))
            assert min(rendered.getpixel(centre)) > 240, (x,row)
    for native_y in (471.9823, 43.4289):
        y = (float(source.mediabox.height)-native_y-TOP)*scale
        samples = [min(max(rendered.getpixel((x,int(y)+dy))) for dy in (-1,0,1))
                   for x in range(96*scale,114*scale)]
        assert min(samples)==0 and max(samples)==255
    by_id = {el.attrib["id"]:el for el in svg.findall(".//s:image",ns)}
    resources = {Path(img.name).stem: img for img in source.images}
    assert set(by_id) == set(IMAGE_ROLE.values()) | {"original-frames-arrows-and-model-blocks"}
    for name, role in IMAGE_ROLE.items():
        el = by_id[role]
        encoded = el.attrib[href].split(",", 1)[1]
        exported = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGBA")
        native = resources[name].image.convert("RGBA")
        assert native.size == exported.size and native.tobytes() == exported.tobytes()
        matrix, op = placements(initial)["/"+name]
        w, _, _, h, x, y = map(float, matrix)
        assert op == b"cm" and float(el.attrib["width"]) == w and float(el.attrib["height"]) == h
        assert float(el.attrib["x"]) == x and abs(float(el.attrib["y"]) - (float(source.mediabox.height)-h-y)) < 1e-6
    if preview:
        page.render(scale=1.5).to_pil().save(preview)
    print("Verified all seven original images, alpha masks and placements; the task boxes use the two palette fills.")
    print("Verified all 12 bullet-free list entries, 14-point variable indents, black section rules and frame strokes.")
    print("Editable labels:",len(svg.findall(".//s:text",ns)))
    print("Source SHA256:",hashlib.sha256(original.read_bytes()).hexdigest())
    for ext in [".pdf",".svg"]:
        path = stem.with_suffix(ext)
        print(path.name,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("here",type=Path)
    parser.add_argument("--original",type=Path)
    parser.add_argument("--preview",type=Path)
    args=parser.parse_args()
    original=args.original or args.here/"illustrator/Figure_2_study_overview.ai"
    if not args.original and not original.is_file():
        original=args.here/"illustrator/fig02_study_overview.ai"
    verify(args.here,original,args.preview)

