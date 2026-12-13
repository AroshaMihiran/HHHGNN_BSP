"""Prepare the Figure 7 print pair from the MATLAB R2026a vector exports."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import pymupdf as fitz
from publication_lettering import place_headings, style_matlab_svg


def axis(page, x, y, up):
    def point(dx, dy):
        return fitz.Point(x+dy, y-dx) if up else fitz.Point(x+dx, y+dy)
    def pair(pt):
        return f"{pt.x:.6f} {pt.y:.6f}"

    colour=(.129,.188,.22)
    a,b=point(-8.7 if up else -11.5,0),point(-3.2 if up else -3.1,0)
    page.draw_line(a,b,width=.45,color=colour)
    outline=page.new_shape()
    v=[point(dx,dy) for dx,dy in ((0,0),(-1.420,.527),(-3.182,1.426),(-4.274,2.378),
                                  (-3.414,0),(-4.274,-2.377),(-3.182,-1.425),(-1.420,-.526))]
    outline.draw_bezier(*v[:4])
    outline.draw_line(v[3],v[4])
    outline.draw_line(v[4],v[5])
    outline.draw_bezier(*v[5:],v[0])
    outline.finish(color=None,fill=colour,closePath=True,width=0)
    outline.commit()
    return (f'<path stroke="#213038" stroke-width="0.45" d="M{pair(a)} L{pair(b)}"/>'
            +'<path fill="#213038" stroke="none" d="M{} C{} {} {} L{} L{} C{} {} {}Z"/>'.format(
                *[pair(t) for t in v],pair(v[0])))


def build(raw, output, face):
    output.mkdir(exist_ok=True,parents=True)
    stem="Figure_7_worked_scaffold_case"
    with TemporaryDirectory() as tmp:
        pdf,svg=Path(tmp)/"headings.pdf",Path(tmp)/"headings.svg"
        titles=place_headings(raw/"worked_scaffold_case.pdf",pdf,face,"matlab")
        style_matlab_svg(raw/"worked_scaffold_case.svg",svg,titles)
        src=svg.read_text(encoding="utf8")
        with fitz.open(pdf) as doc:
            page=doc[0]
            assert page.rect==fitz.Rect(0,0,533,577)
            # The spring, its two endpoints and its label follow the leader in the
            # MATLAB vector stream. Colour these five operations together.
            c=page.get_contents()[0]
            ops=doc.xref_stream(c)
            grey=b".21960785 .23137255 .2509804"
            i=ops.index(grey+b" RG 1.1333335 w 572.")
            assert ops[i:].count(grey)==5
            doc.update_stream(c,ops[:i]+ops[i:].replace(grey,b".4901961 .0941176 .172549"))
            label=src.index(">L29</text>")
            spring=src.rfind("<g ",0,src.rfind('points="572.278',0,label))
            assert 0<label-spring<9000
            src=src[:spring]+src[spring:].replace("#383b40","#7d182c")
            # Raise only the three profile headings to leave room for the axes.
            n=0
            for c in page.get_contents()[1:]:
                ops=doc.xref_stream(c)
                if b"280.956" in ops:
                    doc.update_stream(c,ops.replace(b"280.956",b"291.956"))
                    n+=1
            assert n==3 and src.count(',296.044)"')==3
            src=src.replace(',296.044)"',',285.044)"')
            axes=[axis(page,x,291,True) for x in (36,212.25,390)]
            axes+=[axis(page,x,348,False) for x in (171.381,345.75,524.25)]
            src=src.replace("</svg>",'<g id="profile_axes">'+"\n".join(axes)+"</g></svg>")
            (output/(stem+".svg")).write_text(src,encoding="utf8")
            doc.save(output/(stem+".pdf"),garbage=3,deflate=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("font",type=Path)
    args=parser.parse_args()
    build(args.native,args.output,args.font)
