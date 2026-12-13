"""Export the numbered Illustrator file as a one-page print PDF."""
from pathlib import Path
import argparse
import re
import numpy as np
from pypdf import PdfReader
import pypdfium2 as pdfium
import pymupdf as fitz

def raster(f):
    with pdfium.PdfDocument(f) as d:
        return np.asarray(d[0].render(scale=2).to_pil()).copy()

def strip_hidden_layers(native,doc,page):
    # xdvipdfmx drops the catalog's optional-content visibility when a PDF is
    # imported as a form. Remove only content groups that Illustrator saved
    # OFF. Verify the raw byte ranges against pypdf's actual operator parser.
    reader=PdfReader(native)
    oc=reader.trailer["/Root"].get("/OCProperties")
    if not oc:return
    config=oc.get_object()["/D"]
    if config.get("/BaseState","/ON")!="/ON":raise ValueError("Unexpected layer baseline: "+native.name)
    hidden={v.idnum for v in config.get("/OFF",[])}
    if not hidden:return
    refs=reader.pages[0]["/Resources"].get("/Properties",{})
    hidden_names={str(name) for name,ref in refs.get_object().items() if getattr(ref,"idnum",0) in hidden} if refs else set()
    if not hidden_names:return
    contents=reader.pages[0].get_contents()
    operators=[(args,op) for args,op in contents.operations if op in (b"BMC",b"BDC",b"EMC")]
    data=contents.get_data();out=[];stack=[];marks=[]
    for line in data.splitlines(keepends=True):
        mark=line.strip()
        if mark==b"EMC":
            marks.append(([],b"EMC"))
            off=stack.pop()
            if not off:out.append(line)
            continue
        m=re.fullmatch(rb"/OC\s+(/[^\s]+)\s+BDC",mark)
        if m:
            key=m[1].decode("ascii")
            off=(bool(stack) and stack[-1]) or key in hidden_names
            marks.append((["/OC",key],b"BDC"));stack.append(off)
        if not stack or not stack[-1]:out.append(line)
    if stack or marks!=operators:raise ValueError("Unexpected marked-content framing in "+native.name)
    new=b"".join(out)
    if new!=data:
        dest=doc.get_new_xref();doc.update_object(dest,"<< >>");doc.update_stream(dest,new)
        doc.xref_set_key(page.xref,"Contents",f"{dest} 0 R")

def publish(source, destination):
    if source.resolve()==destination.resolve():
        raise ValueError("Use a separate path for the print PDF.")
    with fitz.open(source) as doc:
        assert len(doc)==1
        page=doc[0]
        strip_hidden_layers(source,doc,page)
        doc.xref_set_key(page.xref,"PieceInfo","null")
        doc.xref_set_key(page.xref,"LastModified","null")
        doc.del_xml_metadata()
        doc.set_metadata({"title":destination.stem.replace("_"," "),"creator":"Adobe Illustrator"})
        raw=doc.tobytes(garbage=4,deflate=True)
    np.testing.assert_array_equal(raster(source),raster(raw))
    destination.write_bytes(raw)
    print("Verified the PDF against the native Illustrator artboard.")

if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("destination",type=Path)
    args=cli.parse_args()
    publish(args.source,args.destination)
