"""Create editable TeX and Illustrator-placeable vector files from the paper's displayed equations."""
import argparse
import csv
import re
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree as ET
import pymupdf


def write_equation(item):
    path, block, number, labels, args = item
    body = re.sub(r"\\label\{[^}]*\}|\\nonumber\b|\\notag\b","",block[2]).strip()
    body = body.replace(r"\vecdelta", r"\boldsymbol{\delta}").replace(r"\vecvar", r"\boldsymbol")
    if block[1] == "align":
        body = "\\begin{aligned}\n"+body+"\n\\end{aligned}"
    stem = number.replace("–","-").replace(".","_")+"_"+labels[0].split(":")[-1]
    tex = args.output/(stem+".tex")
    maths = "amsmath,amssymb" if r"\boldsymbol" in body else "amsmath,amssymb,txfonts"
    tex.write_text("\\documentclass[11pt,border=2pt]{standalone}\n\\usepackage{"+maths+"}\n"
                   "\\begin{document}\n\\(\\displaystyle\n"+body+"\n\\)\n\\end{document}\n", encoding="utf8")
    command = [args.tectonic] + (["--only-cached"] if args.offline else []) + [tex.name]
    result=subprocess.run(command,cwd=args.output,capture_output=True)
    if result.returncode: raise RuntimeError(stem+"\n"+result.stderr.decode("utf8","replace")[-1300:])
    doc = pymupdf.open(tex.with_suffix(".pdf"))
    assert len(doc)==1 and not doc[0].get_images() and doc[0].get_fonts()
    svg=doc[0].get_svg_image(text_as_path=True)
    # SVG user units default to CSS pixels. Specify points to preserve the typeset size.
    svg = re.sub(r'(<svg\b[^>]*?\bwidth=")([\d.]+)(")', r'\g<1>\g<2>pt\3', svg, count=1)
    svg = re.sub(r'(<svg\b[^>]*?\bheight=")([\d.]+)(")', r'\g<1>\g<2>pt\3', svg, count=1)
    tag=ET.fromstring(svg)
    assert any(el.tag.endswith("}path") for el in tag.iter())
    assert not any(el.tag.endswith(("}image","}text")) for el in tag.iter())
    tex.with_suffix(".svg").write_text(svg,encoding="utf8")
    doc.close()
    return [number,", ".join(labels),path.as_posix(),tex.name,tex.with_suffix(".pdf").name,tex.with_suffix(".svg").name]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("aux",type=Path,help="main.aux from the compiled manuscript")
    p.add_argument("output",type=Path)
    p.add_argument("--tectonic",default="tectonic")
    p.add_argument("--offline",action="store_true")
    args=p.parse_args()
    args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    numbers = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{",args.aux.read_text("utf8")))
    items=[]
    includes=set()
    def visit(name):
        if not name.endswith(".tex"): name+=".tex"
        path=Path(name)
        if name in includes:return
        includes.add(name)
        t=(args.source/path).read_text("utf8")
        for m in re.finditer(r"\\input\{([^}]+)\}|\\begin\{(align|equation)\}(.*?)\\end\{\2\}",t,re.S):
            if m[1]:
                visit(m[1]);continue
            labels=re.findall(r"\\label\{([^}]+)\}",m[3])
            if not labels: raise ValueError("Unlabelled equation in "+name)
            numbers_in_block=[numbers[label] for label in labels]
            number=numbers_in_block[0] if len(labels)==1 else numbers_in_block[0]+"–"+numbers_in_block[-1]
            items.append((path,(None,m[2],m[3]),number,labels,args))
    visit("main.tex")
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(write_equation,items))
    with (args.output/"equations.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f);w.writerow(["manuscript_number","LaTeX_labels","manuscript_source","editable_TeX","vector_PDF","outlined_SVG"]);w.writerows(rows)
    print(len(rows),"editable equation blocks;",sum(len(r[1].split(", ")) for r in rows),"manuscript equation labels")
if __name__=="__main__":
    main()

