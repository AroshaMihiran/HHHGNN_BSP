"""Embed the print heading face in the native MATLAB and Illustrator drawings.

Run with PyMuPDF and supply the two original vector PDF exports (for Illustrator
first run prepare_lashing_pdf.py on the PDF-compatible AI master).
All data labels, axes, legends and structural paths originate in the native export.
"""
from argparse import ArgumentParser
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import pymupdf as fitz


def place_headings(source, destination, face, kind):
    font = fitz.Font(fontfile=str(face))
    with fitz.open(source) as doc:
        page = doc[0]
        titles = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = line["spans"]
                heading = "".join(s["text"] for s in spans).strip()
                main = heading.startswith(("(a)", "(b)", "(c)", "(d)")) and spans[0]["size"]>=10.
                sub = kind == "matlab" and heading.startswith(("Horizontal displacement (",
                    "Vertical displacement (", "Rotation about Y (", "Elastic modulus (",
                    "Outer diameter (", "Wall thickness ("))
                if not (main or sub):
                    continue
                box = fitz.Rect(line["bbox"])
                size = 12.7 if kind == "illustrator" else 11.0 if main else 9.1
                title = " ".join(heading.split())
                if main:
                    title = title[:3] + "  " + title[3:].strip()
                x = box.x0 if main else (box.x0+box.x1-font.text_length(title,fontsize=size))/2
                y = spans[0]["origin"][1] + (1.0 if kind == "illustrator" else 0.)
                titles.append((title, x, y, size))
                # A narrow stripe through each glyph suffices to remove the original
                # heading. Existing diagram strokes and their colours stay intact.
                mid = (box.y0+box.y1)/2
                page.add_redact_annot(fitz.Rect(box.x0-.15, mid-.35, box.x1+.15, mid+.35),
                                      fill=False, cross_out=False)
        assert len(titles) == (10 if kind == "matlab" else 4), titles
        page.apply_redactions(images=0,graphics=0,text=0)
        for title,x,y,size in titles:
            page.insert_text((x,y), title, fontsize=size, fontname="DejaVuHeading",
                             fontfile=str(face), color=(.13,.19,.22))
        doc.subset_fonts()
        # MuPDF can write five-digit Unicode scalar values in the font's ToUnicode
        # map for unused mathematical glyphs. PDF requires UTF-16BE destinations.
        for number,_,_,face_name,*_ in page.get_fonts():
            if "DejaVu" not in face_name:
                continue
            kind,value=doc.xref_get_key(number,"ToUnicode")
            if kind=="xref":
                ref=int(value.split()[0])
                raw=doc.xref_stream(ref)
                raw=re.sub(rb"<([0-9A-Fa-f]{5,6})>",
                           lambda m:b"<"+chr(int(m[1],16)).encode("utf-16-be").hex().encode()+b">",raw)
                doc.update_stream(ref,raw)
        doc.save(destination, garbage=3, deflate=True)
    return titles


def style_matlab_svg(source, target, titles):
    # MATLAB emits live text and native polylines. Retain those polylines for the
    # independent structural-geometry check and retain editable SVG text.
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    tree = ET.parse(source)
    parents = {child:parent for parent in tree.iter() for child in parent}
    selected = {" ".join(t.split()):(t,x,y,s) for t,x,y,s in titles}
    seen = set()
    for el in tree.iter("{http://www.w3.org/2000/svg}text"):
        value = " ".join("".join(el.itertext()).split())
        if value not in selected:
            continue
        text,x,y,size = selected[value]
        transform = parents[el].get("transform")
        m = [float(v) for v in transform.removeprefix("matrix(").removesuffix(")").split(",")]
        assert len(m)==6 and m[0]==m[3]==.75 and m[1]==m[2]==0
        el.set("x", str((x-m[4])/m[0]))
        el.set("y", str((y-m[5])/m[3]))
        el.set("font-family","DejaVu Serif")
        el.set("font-weight","700")
        el.set("font-size",str(4*size/3))
        el.text = text
        seen.add(value)
    assert seen == set(selected)
    tree.write(target, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("kind",choices=["matlab","illustrator"])
    cli.add_argument("native_pdf",type=Path)
    cli.add_argument("published_pdf",type=Path)
    cli.add_argument("font",type=Path,help="DejaVuSerif-Bold.ttf")
    cli.add_argument("--native-svg",type=Path)
    cli.add_argument("--published-svg",type=Path)
    args = cli.parse_args()
    labels=place_headings(args.native_pdf,args.published_pdf,args.font,args.kind)
    if args.native_svg:
        style_matlab_svg(args.native_svg,args.published_svg,labels)
