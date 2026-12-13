"""Draw the training objectives at their final printed size.

From the manuscript directory run: python reproduce/training_objectives.py figures
The joint motions and equilibrium sketch are schematic. The applied-load detail
uses the companion projection of the reference structure.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.path import Path as DrawPath


WIDTH, HEIGHT = 466, 251
INK, REFERENCE, GUIDE = "#202020", "#404040", "#777777"
# Member colours follow the FEM figure. Force colours follow the grid-shell equilibrium drawing.
STANDARD, LEDGER, TRANSOM = "#426378", "#B67A32", "#428866"
WORKING_LOAD, SUPPORT_REACTION, END_ACTION = "#B31919", "#195299", "#711E96"
DASH = (0, (4, 2.8))
DOT = (0, (1.1, 2.0))
GEOMETRY = Path(__file__).with_name("loss_joint_detail.json")


def diagram(output, geometry=GEOMETRY):
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "font.size": 9.2, "mathtext.fontset": "stix",
        "svg.hashsalt": "scaffold-training-objectives", "svg.fonttype": "none",
        "pdf.fonttype": 42, "lines.solid_capstyle": "butt",
        "hatch.linewidth": .35,
    })
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")

    def text(x, y, value, size=9, *, bold=False, align="left", italic=False, color=INK):
        ax.text(x, y, value, fontsize=size, va="baseline", ha=align, color=color,
                fontweight="bold" if bold else "normal",
                fontstyle="italic" if italic else "normal", zorder=8)

    def stroke(points, *, color=INK, lw=.8, ls="-", order=3):
        ax.plot(*zip(*points), color=color, lw=lw, ls=ls, zorder=order)

    def arrow(start, end, *, lw=.8, head=5.6, color=INK):
        ax.annotate("", end, start, arrowprops={
            "arrowstyle": "-|>", "linewidth": lw, "mutation_scale": head,
            "shrinkA": 0, "shrinkB": 0, "color": color}, zorder=6)

    def node(x, y, *, hollow=True, size=3.5, color=INK):
        ax.plot(x, y, "o", ms=size, mfc="white" if hollow else color,
                mec=color, mew=.8, zorder=7)

    def curve(points, *, reference=False):
        curve_path = DrawPath(points, [DrawPath.MOVETO] + [DrawPath.CURVE4]*(len(points)-1))
        ax.add_patch(PathPatch(curve_path, fill=False, edgecolor=REFERENCE if reference else INK,
                               lw=1.15, ls=DASH if reference else "-", zorder=3))

    def polar(x, y, radius, degrees):
        angle = math.radians(degrees)
        return x+radius*math.cos(angle), y-radius*math.sin(angle)

    def section_mark(x, y, angle, half_length, *, reference=False):
        # An equal length on each side makes this a section director, not a tangent.
        for radius in (-half_length, half_length):
            stroke([(x, y), polar(x, y, radius, angle)], color=REFERENCE if reference else INK,
                   lw=1.1, ls=DASH if reference else "-")

    def arc_arrow(x, y, radius, start, end, *, color=INK):
        pts = [polar(x, y, radius, start+(end-start)*k/32) for k in range(33)]
        stroke(pts, lw=.8, color=color)
        arrow(pts[-6], pts[-1], lw=.8, head=5.6, color=color)

    def spring(start, end, amplitude=2.3, teeth=4):
        x, y = start
        dx, dy = end[0]-x, end[1]-y
        length = math.hypot(dx, dy)
        points = [start, (x+.12*dx, y+.12*dy)]
        for k in range(2*teeth):
            t = .18 + .64*k/(2*teeth-1)
            v = amplitude*(-1)**k
            points.append((x+t*dx-v*dy/length, y+t*dy+v*dx/length))
        points.extend([(x+.88*dx, y+.88*dy), end])
        stroke(points, lw=.95, order=5)

    def culm(start, end, width, fill):
        x, y = start
        dx, dy = end[0]-x, end[1]-y
        half = width/(2*math.hypot(dx, dy))
        u, v = -dy*half, dx*half
        outlines = [(x+u, y+v), (x+dx+u, y+dy+v),
                    (x+dx-u, y+dy-v), (x-u, y-v)]
        ax.add_patch(Polygon(outlines, closed=True, facecolor=fill,
                             edgecolor=INK, linewidth=.48, zorder=4))

    text(2, 10, "(a)  Supervised loss", 11.5, bold=True)
    text(2, 28, "Forward joint motion", 10.0, bold=True)
    text(205, 28, "Inverse targets", 10.0, bold=True)
    stroke([(200, 19), (200, 122)], color="#000000", lw=.55, ls=(0,(3,2)))
    text(3, 44, "Joint position", 9.1)
    text(168, 44, "Section rotation", 9.1, align="center")
    ref, pred = (43, 68), (71, 84)
    curve([(4, 63), (19, 60), (30, 63), ref,
           (61, 73), (86, 66), (98, 62)], reference=True)
    curve([(4, 63), (23, 62), (48, 89), pred,
           (87, 82), (93, 71), (98, 62)])
    for x, y in (ref, pred):
        stroke([(x, y), (x, 108)], color=GUIDE, lw=.5, ls=DOT, order=1)
        stroke([(x, y), (112, y)], color=GUIDE, lw=.5, ls=DOT, order=1)
    # FEM and inferred section orientations are drawn with equal total length.
    for (x, y), angle, is_ref in ((ref, 112, True), (pred, 61, False)):
        section_mark(x, y, angle, 17.5, reference=is_ref)
        node(x, y, hollow=is_ref, size=3.8, color=REFERENCE if is_ref else INK)
    arrow((ref[0], 105), (pred[0], 105))
    text(57, 118, r"$\Delta U_x$", align="center")
    arrow((110, ref[1]), (110, pred[1]))
    text(114, 80, r"$\Delta U_z$")
    arrow((7, 105), (7, 88), lw=.68, head=5)
    arrow((7, 105), (24, 105), lw=.68, head=5)
    text(4, 85, r"$Z$", 8)
    text(27, 108, r"$X$", 8)
    # The front elevation is viewed along +Y.
    node(7, 105, size=5.9)
    stroke([(5.25, 103.25), (8.75, 106.75)], lw=.53, order=8)
    stroke([(5.25, 106.75), (8.75, 103.25)], lw=.53, order=8)
    text(4.1, 116.5, r"$Y$", 8)

    cx, cy = 168, 79
    section_mark(cx, cy, 112, 25, reference=True)
    section_mark(cx, cy, 61, 25)
    node(cx, cy, size=3.0)
    arc_arrow(cx, cy, 17, 112, 61)
    text(168, 118, r"$\Delta R_y$", align="center")
    # Put the key alongside the panel title so the space below the profiles
    # is available for dimensions rather than another row of labels.
    stroke([(200, 7), (220, 7)], color=REFERENCE, ls=DASH, lw=.95)
    node(210, 7, size=3.1, color=REFERENCE)
    text(224, 10, "FEM", 8.8)
    stroke([(255, 7), (275, 7)], lw=1.0)
    node(265, 7, hollow=False, size=3.1)
    text(279, 10, "Prediction", 8.8)

    text(233, 44, "Culm section", 9.1, align="center")
    text(301, 44, "Lashing", 9.1, align="center")
    ox, oy = 232, 74
    ax.add_patch(Circle((ox, oy), 13.7, facecolor="white", edgecolor=INK,
                        linewidth=.9, hatch="//////", zorder=1))
    ax.add_patch(Circle((ox, oy), 8.1, facecolor="white", edgecolor=INK,
                        linewidth=.8, zorder=2))
    stroke([(ox-20.8, oy), (ox+20.8, oy)], color=REFERENCE, ls=DASH, lw=.54)
    stroke([(ox, oy-20.8), (ox, oy+18.6)], color=REFERENCE, ls=DASH, lw=.54)
    text(255, 77, r"$y'$", 8.2)
    text(236, 56, r"$z'$", 8.2)
    arrow((209, 92), (222.2, 81.4), lw=.6, head=4.3)
    text(203, 97, r"$A$", 8.7)
    text(233, 105, r"$I_{y'}=I_{z'}=I$", 8.7, align="center")
    text(233, 118, r"$EA,\ EI$", 9.3, align="center")

    culm((284, 59), (284, 88), 3.4, STANDARD)
    culm((294, 63), (321, 63), 3.4, LEDGER)
    spring((284, 82), (304, 63), amplitude=2, teeth=3)
    node(284, 82, size=3.3)
    node(304, 63, size=3.3)
    text(300, 114, r"$K_{Ux},\ K_{Uz},\ K_{Ry}$", 9.0, align="center")

    # The same Blender camera projects the member silhouettes, both joints
    # and the FEM horizontal reaction direction.
    data = json.loads(geometry.read_text("utf8"))
    view_scale = 1.29

    def plane(point):
        return (334 + view_scale*data["width"]*point[0],
                53 + view_scale*data["height"]*point[1])

    members = {"Transverse horizontal putlog (+Y)": "white",
               "Putlog-connected standard": STANDARD, "Ledger B5": LEDGER,
               "Loaded transom end": TRANSOM}
    for item in data["objects"]:
        xy = [plane(point) for point in item["outline"]]
        ax.add_patch(Polygon(xy, closed=True, facecolor=members[item["name"]], edgecolor=INK,
                             linewidth=.65, joinstyle="round", zorder=3.4))
    lx, ly = plane(data["load"])
    px, py = plane(data["putlog"])
    rx, ry = plane(data["reaction_direction"])
    tx, ty = plane(data["putlog_tip"])
    text(lx, 44, "Free joint", 9.1, align="center")
    text(tx+2, 44, "Putlog", 9.1, align="center")
    # An open leader points into the exposed strut, clear of the reaction at its foot.
    strut_body = (px+.78*(tx-px), py+.78*(ty-py))
    ax.annotate("", xy=strut_body, xytext=(tx+4, 48), arrowprops={
        "arrowstyle": "->", "linewidth": .6, "mutation_scale": 6.0,
        "shrinkA": 0, "shrinkB": 0, "color": REFERENCE}, zorder=6)
    arrow((lx, ly-20), (lx, ly-2.1), lw=1.0, head=7.0, color=WORKING_LOAD)
    text(lx+4, ly-11.6, r"$P$", 9.1, color=WORKING_LOAD)
    arrow((px, py), (rx, ry), lw=1.0, head=7.5, color=SUPPORT_REACTION)
    text((px+rx)/2, (py+ry)/2-6, r"$\mathbf{R}_h$", 9.2, align="center", color=SUPPORT_REACTION)
    ax.plot(px, py, "D", ms=3.7, mfc="white", mec=INK, mew=.7, zorder=7)
    node(lx, ly, size=3.3)

    # Downward load magnitudes are positive; global Z points upwards.
    text(lx, 118, r"$S_z=-(P+W_f)$", 8.7, align="center")
    text(px, 118, r"$S_z=-W_p$", 8.7, align="center")

    text(2, 141, "(b)  Equilibrium loss", 11.5, bold=True)
    text(2, 160, "Lashing geometry", 10.0, bold=True)
    text(126, 160, r"End actions at $j$", 10.0, bold=True)
    text(236, 160, "Vertical balance at $j$", 10.0, bold=True)
    # Front and rear members have flat cut ends, and the spring joins their
    # offset nodes. The crossing of the projected outlines is not a third node.
    culm((21, 171), (21, 226), 4.2, STANDARD)
    culm((2.3, 191), (109, 191), 4.2, LEDGER)
    spring((21, 214), (64, 191), amplitude=2.7)
    node(21, 214, size=4.0)
    node(64, 191, size=4.0)
    text(11, 218, r"$i$")
    text(62, 182, r"$j$")
    text(38, 186, r"$L$")
    text(91, 186, r"$R$")
    text(49, 213, r"$\ell$")
    text(2, 244, r"$i$ standard, $j$ ledger", 8.9)

    jx, jy = 153, 204
    arrow((jx, jy), (jx+31, jy), lw=.9, head=6.5, color=END_ACTION)
    arrow((jx, jy), (jx, jy-27), lw=.9, head=6.5, color=END_ACTION)
    arc_arrow(jx, jy, 15.4, 291, 166, color=END_ACTION)
    node(jx, jy, size=3.4)
    text(jx+34, jy+2, r"$f_x$", 9.5)
    text(jx+3, jy-26, r"$f_z$", 9.5)
    text(124, jy+8, r"$m_y$", 9.5)
    text(126, 244, r"$\mathbf{a}_j=\mathbf{a}_L+\mathbf{a}_R+\mathbf{a}_\ell$", 9.7)

    text(236, 183, "Forward", 9.7, italic=True)
    text(294, 183, r"$r_z=(\mathbf{K}\,\hat{\mathbf{u}})_{j,z}-F_{j,z}$", 11.5)
    text(236, 198, "Known stiffness and load, predicted motion.", 9.0)
    text(236, 226, "Inverse", 9.7, italic=True)
    text(294, 226, r"$r_z=(\hat{\mathbf{K}}\,\mathbf{u}_{\rm obs})_{j,z}-\hat S_{j,z}$", 11.5)
    text(236, 241, "Observed motion, predicted stiffness and net force.", 9.0)

    output.mkdir(parents=True, exist_ok=True)
    from publication_fonts import style_plot
    style_plot(fig)
    for ext, metadata in (
            ("pdf", {"Title": "Training losses for the scaffold models",
                     "CreationDate": None, "ModDate": None}),
            ("svg", {"Title": "Training losses for the scaffold models", "Date": None})):
        fig.savefig(output / f"training_objectives.{ext}", format=ext,
                    facecolor="white", metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="output directory for the PDF and SVG")
    parser.add_argument("--geometry", type=Path, default=GEOMETRY,
                        help="projected member geometry used in the applied-load detail")
    args = parser.parse_args()
    diagram(args.output, args.geometry)
