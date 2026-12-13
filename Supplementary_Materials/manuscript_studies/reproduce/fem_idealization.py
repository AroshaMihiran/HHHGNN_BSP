"""Set the author's scaffold and four lashing renderings with print-size labels.

python reproduce/fem_idealization.py figures/illustrator/fig03_fem.ai figures/fem_idealization.pdf
Uses the PDF-compatible Illustrator master. Requires pypdf, Pillow and ReportLab.
"""
import argparse
import math
import re
from pathlib import Path

from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from publication_fonts import register_print_fonts
register_print_fonts()


WIDTH, HEIGHT = 466, 583
INK = "#172a33"
GRAY = "#556770"
RULE = "#000000"
# The putlog is distinguished from the sky-blue standard–ledger offset.
NODE = {"Standard": "#243B6B", "Ledger": "#D55E00", "Brace": "#9A6B55",
        "Putlog": "#FFD045", "Ground": "#202020"}
PUTLOG_EDGE = "#423216"
# Centres and radii of the twelve cyan putlog markers in the author's /Im0 raster.
# One highlighted marker in the top row is larger in the original artwork.
PUTLOG_MARKERS = (
    (890,144,9), (1457,250,17), (2024,355,9), (2591,460,9),
    (890,620,9), (1457,726,9), (2024,831,9), (2591,936,9),
    (890,1096,9), (1457,1202,9), (2024,1307,9), (2591,1412,9),
)
# Original Figure 1/2 RGB drawing operands, rounded to the nearest 8-bit value.
AXES = {"X": "#ED1C24", "Y": "#00AEEF", "Z": "#8DC63F"}
LOADS = ("#A54A36", "#7E4C6D")
REACTION = "#C83233"
TIMES, BOLD, ITALIC = "PaperRoman", "PaperBold", "PaperItalic"

# Joint and spring colours are printed in the /Im0 legend in the Illustrator master.
# The four entries retain the author's preferred order of lashing details.
LASHINGS = [
    ("Standard–ledger", "/Im5", "#0072B2", "#56B4E9", "#D8780B"),
    ("Transom–ledger", "/Im4", "#009E73", "#8ABF45", "#259E48"),
    ("Brace–corner", "/Im2", "#C51B7D", "#E69F00", "#8756BB"),
    ("Brace–brace", "/Im3", "#7B3294", "#CC79A7", "#CF303B"),
]


class Plate:
    """All layout coordinates are in final-size typographic points from the top."""

    def __init__(self, output):
        self.canvas = Canvas(str(output), pagesize=(WIDTH, HEIGHT), invariant=1,
                             pageCompression=1)
        self.canvas.setTitle("Finite-element representation of the scaffold")

    def text(self, x, y, value, size=10, font=TIMES, centered=False, color=INK):
        if value.startswith("(") and font == BOLD:
            font = "PaperTitle"
            size *= 1.04
        elif size >= 9 and font == TIMES:
            size *= 1.035
        if centered:
            x -= stringWidth(value, font, size)/2
        if x < -.02 or x + stringWidth(value, font, size) > WIDTH + .02:
            raise ValueError(f"Label extends beyond the figure: {value}")
        self.canvas.setFont(font, size)
        self.canvas.setFillColor(HexColor(color))
        self.canvas.drawString(x, HEIGHT-y, value)

    def line(self, points, color, width, closed=False, fill=None):
        path = self.canvas.beginPath()
        path.moveTo(points[0][0], HEIGHT-points[0][1])
        for x,y in points[1:]:
            path.lineTo(x, HEIGHT-y)
        if closed:
            path.close()
        divider = len(points)==2 and (points[0][0]==0 and points[1][0]==WIDTH or points==[(248,240),(248,418)])
        self.canvas.setDash([3,2] if divider else [])
        self.canvas.setStrokeColor(HexColor("#000000" if divider else color))
        self.canvas.setLineWidth(width)
        if fill:
            self.canvas.setFillColor(HexColor(fill))
        self.canvas.drawPath(path, stroke=int(width>0), fill=int(fill is not None))

    def arrow(self, start, end, color, width=1.0, head=4.0):
        x,y = end
        dx,dy = x-start[0], y-start[1]
        length = math.hypot(dx,dy)
        dx,dy = dx/length,dy/length
        self.line([start,end],color,width)
        self.line([(x,y),(x-head*dx+.40*head*dy,y-head*dy-.40*head*dx),
                   (x-head*dx-.40*head*dy,y-head*dy+.40*head*dx)],color,0,True,color)

    def dot(self,x,y,r,color):
        self.canvas.setFillColor(HexColor(color))
        self.canvas.circle(x,HEIGHT-y,r,stroke=0,fill=1)

    def picture(self, obj, x, y, w, h, crop=None):
        rgba = obj.image.convert("RGBA")
        if crop:
            rgba = rgba.crop(crop)
        rgba = rgba.crop(rgba.getbbox())
        scale = min(w/rgba.width,h/rgba.height)
        draw_w,draw_h = rgba.width*scale,rgba.height*scale
        self.canvas.drawImage(ImageReader(rgba), x+(w-draw_w)/2,
                              HEIGHT-y-(h+draw_h)/2, draw_w, draw_h, mask="auto")

    def formula(self, x, y, expression, size=10.3, font=ITALIC, color=INK):
        """Typeset a short mathematical expression with baseline-correct indices."""
        for token in re.split(r"([_^]\{[^}]+\})", expression):
            if not token:
                continue
            if token.startswith(("_{" , "^{")):
                index_size = size*.79
                value = token[2:-1]
                self.text(x,y+(2.4 if token[0] == "_" else -3.3),value,index_size,font,color=color)
                x += stringWidth(value,font,index_size)
            else:
                self.text(x,y,token,size,font,color=color)
                x += stringWidth(token,font,size)
        return x

    def matrix(self, x, y, rows, cell, step, size=10.2, font=ITALIC, color=INK):
        """Draw a matrix on its physical row and column centres."""
        w, h = len(rows[0])*cell, len(rows)*step
        for j,direction in [(x,1),(x+w,-1)]:
            self.line([(j+direction*4,y),(j,y),(j,y+h),(j+direction*4,y+h)],color,.8)
        for i,row in enumerate(rows):
            for j,value in enumerate(row):
                self.text(x+(j+.5)*cell,y+(i+.5)*step+size*.31,value,size,font,True,color)

    def spring(self, a, b, color):
        dx,dy = b[0]-a[0],b[1]-a[1]
        length = math.hypot(dx,dy)
        nx,ny = -dy/length,dx/length
        points = [a]
        for pos,offset in [(0.16,0.),(.22,2.),(.33,-2.),(.44,2.),(.55,-2.),
                           (.66,2.),(.77,-2.),(.84,0.)]:
            points.append((a[0]+pos*dx+offset*nx,a[1]+pos*dy+offset*ny))
        self.line(points+[b],color,1.4)


def recolour_putlogs(image):
    """Change only original cyan putlog pixels within their registered footprints."""
    source = (0,191,196)
    target = bytes.fromhex(NODE["Putlog"][1:])
    pixels = image.load()
    for cx,cy,radius in PUTLOG_MARKERS:
        count = 0
        for yy in range(cy-radius-2,cy+radius+3):
            for xx in range(cx-radius-2,cx+radius+3):
                pixel = pixels[xx,yy]
                delta = [a-b for a,b in zip(pixel[:3],source)]
                if pixel[3] and max(map(abs,delta)) <= 36:
                    pixels[xx,yy] = tuple(max(0,min(255,a+d)) for a,d in zip(target,delta)) + (pixel[3],)
                    count += 1
        if count < 30:
            raise ValueError(f"Original putlog marker missing at ({cx}, {cy}).")


def diamond(p,x,y,r,width):
    p.line([(x,y-r),(x+r,y),(x,y+r),(x-r,y)],PUTLOG_EDGE,width,True)


def putlog_outlines(p, crop, left, top, scale, width):
    for cx,cy,radius in PUTLOG_MARKERS:
        if crop[0] <= cx < crop[2] and crop[1] <= cy < crop[3]:
            diamond(p,left+(cx-crop[0])*scale,top+(cy-crop[1])*scale,
                    max(1.65,1.52*radius*scale),width)


def scaffold(p, page):
    p.text(1,12,"(a)  Scaffold, mesh and joint detail",13,BOLD)
    p.picture(page.images["/Im1"],1,26,113,123)
    p.arrow((110,94),(127,94),INK,.9,4)

    # Coordinates in the original Illustrator image. The native mesh and legend
    # are one raster separated by a transparent strip. Reuse the mesh twice.
    image = page.images["/Im0"].image.convert("RGBA")
    bbox = image.crop((0,0,2900,image.height)).getbbox()
    recolour_putlogs(image)
    x0,y0,x1,y1 = bbox
    scale = 146/(y1-y0)
    x,y = 130,19
    p.canvas.drawImage(ImageReader(image.crop(bbox)),x,HEIGHT-y-146,
                       (x1-x0)*scale,146,mask="auto")
    putlog_outlines(p,bbox,x,y,scale,.56)
    detail = (2360,370,2657,568)
    dx0,dy0,dx1,dy1 = detail
    frame = [(x+(dx0-x0)*scale,y+(dy0-y0)*scale),
             (x+(dx1-x0)*scale,y+(dy0-y0)*scale),
             (x+(dx1-x0)*scale,y+(dy1-y0)*scale),
             (x+(dx0-x0)*scale,y+(dy1-y0)*scale)]
    p.line(frame,"#202020",.85,True)
    p.line([frame[1],(290,frame[1][1]),(310,45)],GRAY,.65)
    p.text(310,28,"Enlarged joint detail",10.5,BOLD)
    detail_w = 154
    detail_h = detail_w*(dy1-dy0)/(dx1-dx0)
    # Keep the same physical window including transparent margins at its edges.
    p.canvas.drawImage(ImageReader(image.crop(detail)),310,HEIGHT-33-detail_h,
                       detail_w,detail_h,mask="auto")
    putlog_outlines(p,detail,310,33,detail_w/(dx1-dx0),.95)
    p.line([(310,33),(464,33),(464,33+detail_h),(310,33+detail_h)],"#202020",.65,True)
    p.text(317,48,"Standard–ledger offset",9.4)
    p.line([(371,51),(381,60),(389,78),(408,93)],GRAY,.6)
    p.text(426,48,"Putlog",9.4)
    p.line([(436,51),(436,63),(431,71)],GRAY,.6)
    origin = (291,148)
    for end,txt,tx,ty in [((304,151),"X",305,154),((299,142),"Y",301,141),
                           ((291,135),"Z",288,132)]:
        p.arrow(origin,end,AXES[txt],1.15,3.5)
        p.text(tx,ty,txt,9.7,ITALIC,color="#202020")
    p.dot(*origin,1.4,"#202020")
    p.line([(0,170),(WIDTH,170)],RULE,.75)
    p.text(1,184,"Subdivision joints",10.7,BOLD)
    p.text(135,184,"Restrained translations",10.7,BOLD)
    p.text(323,184,"Loads and reactions",10.7,BOLD)
    for yy,name in [(198,"Standard"),(212,"Ledger"),(226,"Brace")]:
        p.dot(5,yy-3,2.7,NODE[name]); p.text(14,yy,name,9.8)
    p.dot(139,195,2.7,NODE["Putlog"])
    diamond(p,139,195,4.1,.85)
    p.text(148,198,"Putlog: X, Y",9.8)
    p.dot(139,204.5,2.5,NODE["Ground"])
    p.line([(139,205),(135,212),(143,212)],NODE["Ground"],0,True,NODE["Ground"])
    p.text(148,212,"Ground: X, Y, Z",9.8)
    for xx,col in [(327,LOADS[0]),(334,LOADS[1])]:
        p.arrow((xx,189),(xx,200),col,1.3,4)
    p.text(343,198,"Applied loads",9.8)
    p.arrow((330,214),(330,203),REACTION,1.3,4)
    p.text(343,212,"Reaction",9.8)
    p.text(135,226,"Crossing joint and spring colours appear in (d).",9.6)


def mechanisms(p):
    p.line([(0,232),(WIDTH,232)],RULE,.75)
    p.text(1,248,"(b)  Timoshenko beam element",12,BOLD,color=RULE)
    p.text(255,248,"(c)  Lashing element",12,BOLD,color=RULE)
    p.line([(248,240),(248,418)],RULE,.65)

    # Motion and signs follow the local (axial, transverse, rotation) order of
    # the solver's local x-y bending block. Positive theta is counterclockwise.
    yi=270; xi,xj=37,181
    p.line([(xi,yi),(xj,yi)],"#ae7535",3.3)
    for xx,lab in [(xi,"i"),(xj,"j")]:
        p.dot(xx,yi,2.7,RULE);p.text(xx-2,yi+12,lab,10.4,color=RULE)
    p.arrow((xi+3,yi),(xi+31,yi),RULE,.9,4)
    p.text(xi+25,yi-4,"u",10.2,color=RULE)
    p.arrow((xi,yi-2),(xi,yi-16),RULE,.9,4)
    p.text(xi-10,yi-13,"v",10.2,color=RULE)
    arc = [(xi+11*math.cos(math.radians(a)),yi-11*math.sin(math.radians(a)))
           for a in range(110,231,5)]
    p.line(arc,RULE,.75);p.arrow(arc[-3],arc[-1],RULE,.75,3.2)
    p.text(xi-20,yi+6,"θ",10,"Symbol",color=RULE)
    p.text(108,yi-4,"L",10.5,TIMES,True,RULE)
    p.text(1,295,"Order at each end: axial u, transverse v, rotation θ.",10,color=RULE)
    beam_matrix = [["a","0","0","−a","0","0"],
                   ["0","b","c","0","−b","c"],
                   ["0","c","d","0","−c","e"],
                   ["−a","0","0","a","0","0"],
                   ["0","−b","−c","0","b","−c"],
                   ["0","c","e","0","−c","d"]]
    p.formula(5,339,"K_{beam} =",11.1,TIMES,RULE)
    p.matrix(49,301,beam_matrix,29,12,10.5,TIMES,RULE)
    p.formula(1,387,"a = EA/L,   b = 12s,   c = 6Ls",10.5,TIMES,RULE)
    p.formula(1,401,"d = (4 + φ)L²s,   e = (2 − φ)L²s",10.5,TIMES,RULE)
    p.formula(1,415,"s = EI/[(1 + φ)L³],   φ = 12EI/(κGA L²)",10.3,TIMES,RULE)

    # The drawings separate the coincident nodes in elevation. Arrows are
    # spring end forces or moments due to relative motion of the two culms.
    for x,heading in [(275,"Spring forces"),(381,"Spring moments")]:
        p.text(x+18,263,heading,10.1,BOLD,True,RULE)
        joint_i=(x,283)
        joint_j=(x+47,290)
        p.line([(x,269),(x,300)],"#426378",2.8)
        p.line([(x+39,290),(x+64,290)],"#b67a32",2.8)
        p.spring(joint_i,joint_j,"#313131")
        p.dot(*joint_i,2.7,"#0072B2")
        p.dot(*joint_j,2.7,"#56B4E9")
        p.text(x+4,279,"i",9.7,color=RULE)
        p.text(x+37,301,"j",9.7,color=RULE)
        if heading == "Spring forces":
            p.arrow((x-6,284),(x-6,270),RULE,.95,4.2)
            p.arrow((x+47,294),(x+47,308),RULE,.95,4.2)
        else:
            for (cx,cy),start,stop in [(joint_i,110,245),(joint_j,155,20)]:
                arc=[(cx+9.5*math.cos(math.radians(a)),cy-9.5*math.sin(math.radians(a)))
                     for a in range(start,stop+(1 if stop>start else -1),5 if stop>start else -5)]
                p.line(arc,RULE,.95)
                p.arrow(arc[-3],arc[-1],RULE,.95,3.8)
    p.text(255,320,"Vertical standard (i) and horizontal ledger (j).",9.7,color=RULE)
    p.formula(257,346,"K_{link} =",11.1,TIMES,RULE)
    p.matrix(303,326,[["D","−D"],["−D","D"]],35,16,11.4,TIMES,RULE)
    p.formula(255,374,"D = diag(k_{Ux}, k_{Uy}, k_{Uz}, k_{Rx}, k_{Ry}, k_{Rz})",10.7,TIMES,RULE)
    p.text(255,390,"Three translations and three rotations per end.",9.7,color=RULE)
    p.text(255,403,"Translational stiffness (kN/m)",9.7,color=RULE)
    p.text(255,416,"Rotational stiffness (kN·m/rad)",9.7,color=RULE)




def lashings(p,page):
    p.line([(0,426),(WIDTH,426)],RULE,.75)
    p.text(1,442,"(d)  Lashing and spring at the same crossing",12,BOLD)
    # Two bars in each original-crossing orientation. The section through a brace
    # corner is split for display, exposing the spring endpoints.
    plots = [
        ([(4,15),(100,35)],[(47,4),(47,47)],(47,35),(71,28.96),"#b67a32","#426378"),
        ([(5,11),(100,34)],[(24,43),(79,13)],(73,27.46),(46,31),"#b67a32","#428866"),
        ([(9,0),(44,29),(68,47)],[(70,4),(70,47)],(70,12),(45,31),"#7650a3","#426378"),
        ([(13,1),(62,46)],[(17,45),(92,6)],(41,26.71),(61,22.12),"#7650a3","#7650a3"),
    ]
    for idx,(name,obj,main,offset,spring) in enumerate(LASHINGS):
        x=idx*(WIDTH/4)
        mid=x+WIDTH/8
        p.text(mid,459,name,10.4,BOLD,True)
        p.picture(page.images[obj],x+9,464,WIDTH/4-18,40)
        a,b,i,j,ca,cb=plots[idx]
        def place(pt):
            return (x+8+pt[0],506+pt[1]*.90)
        p.line([place(q) for q in a],ca,2.5)
        p.line([place(q) for q in b],cb,2.5)
        p.spring(place(i),place(j),spring)
        p.dot(*place(i),2.7,main);p.dot(*place(j),2.7,offset)
        p.dot(x+11,559,2.5,main);p.text(x+17,562,"Joint",9.6)
        p.dot(x+48,559,2.5,offset);p.text(x+54,562,"Offset joint",9.6)
    p.text(1,579,"The spring joins two coincident nodes. The drawings separate them for clarity.",9.6)


def export(source,output):
    page, = PdfReader(source).pages
    if abs(float(page.mediabox.width)-852.336) > .01:
        raise ValueError("Expected original finite-element Illustrator master.")
    plate=Plate(output)
    scaffold(plate,page)
    mechanisms(plate)
    lashings(plate,page)
    plate.canvas.showPage()
    plate.canvas.save()


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("source",type=Path)
    arg.add_argument("output",type=Path)
    args=arg.parse_args()
    export(args.source,args.output)
