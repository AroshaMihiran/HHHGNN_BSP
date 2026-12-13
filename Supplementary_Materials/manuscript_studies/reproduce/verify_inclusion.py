"""Check that both worked vector figures survive actual TeX inclusion."""
from pathlib import Path
import argparse
import os
import subprocess
import tempfile

import numpy as np
import pypdfium2 as pdfium


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures",type=Path)
    parser.add_argument("tex",type=Path)
    parser.add_argument("cache",type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        names=["worked_scaffold_case","worked_lashing_balance"]
        names=[n if (args.figures/(n+".pdf")).exists() else "Figure_%s_%s" % (i+7,n) for i,n in enumerate(names)]
        body=[r"\documentclass{article}",r"\usepackage{graphicx,geometry}",
              r"\geometry{margin=15mm}",r"\begin{document}\pagestyle{empty}"]
        for index,name in enumerate(names):
            (root/(name+".pdf")).write_bytes((args.figures/(name+".pdf")).read_bytes())
            if index: body.append(r"\newpage")
            body.append(r"\noindent\includegraphics[width=\linewidth]{"+name+".pdf}")
        body.append(r"\end{document}")
        (root/"proof.tex").write_text("\n".join(body),encoding="utf-8")
        subprocess.run([str(args.tex.resolve()),"--only-cached","proof.tex"],cwd=root,
                       env=dict(os.environ,TECTONIC_CACHE_DIR=str(args.cache.resolve())),
                       capture_output=True,check=True)
        with pdfium.PdfDocument(root/"proof.pdf") as d:
            assert len(d)==2
            for i,name in enumerate(names):
                page=d[i]
                txt=page.get_textpage().get_text_range()
                img=np.asarray(page.render(scale=1.35).to_pil())
                count=np.count_nonzero(np.min(img[:,:,:3],axis=-1)<130)
                with pdfium.PdfDocument(args.figures/(name+".pdf")) as single:
                    native=single[0]
                    scale=1.35*(page.get_width()-30*72/25.4)/native.get_width()
                    img0=np.asarray(native.render(scale=scale).to_pil())
                    direct=np.count_nonzero(np.min(img0[:,:,:3],axis=-1)<130)
                assert direct>5000 and 0.9<count/direct<1.1,(i,count,direct)
                for label in [["1 kN","J1069","L29","J1361"],["J497","920.91","1001.10","1.16"]][i]:
                    assert label in txt,(i,label)
                if i==0:
                    assert "F5" in txt
                print(name,"verified in compiled PDF:",count,"dark pixels")


if __name__=="__main__":
    main()
