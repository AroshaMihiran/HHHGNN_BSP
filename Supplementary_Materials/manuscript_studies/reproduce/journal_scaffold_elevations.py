"""Draw Figures 10 and 11 from the verified native-mesh, controlled-load fields.

python journal_scaffold_elevations.py --fields data/scaffold_example_fields.npz --out figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib import patheffects
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
import numpy as np


TASKS = ("forward", "inverse")
MODELS = ("reference", "A1", "A3", "A4", "A5", "A7")
NAMES = ("FEM", "GNN", "H", "HH", "HHH", "HHH+Phy")
MODEL_COLORS = dict(zip(MODELS[1:], ("#606568", "#cd741d", "#37834d", "#7254a3", "#255f91")))
ERROR_PALETTE = colors.LinearSegmentedColormap.from_list(
    "scaffold_error", ["#436070", "#768f8a", "#afad87", "#ccab72", "#a05526"], N=512)
ERROR_SCALE = colors.PowerNorm(gamma=.5, vmin=0, vmax=100, clip=True)
DASH = (0, (2.8, 1.65))
INK, FEM = "#253139", "#49525a"
LOAD = "#824568"
MAGNIFICATION = 20
WIDTH = 500
HEIGHT = {"forward": 353, "inverse": 353}


def score_at_joints(observed, estimated, mask):
    scales = np.array([np.sqrt(np.mean(observed[valid, i] ** 2))
                       for i, valid in enumerate(mask.T)])
    sq = np.where(mask, ((estimated - observed) / scales) ** 2, 0.)
    n = mask.sum(axis=1)
    mean = np.full(len(n), np.nan)
    np.divide(sq.sum(axis=1), n, out=mean, where=n > 0)
    return 100 * np.sqrt(mean)


def coordinates(xyz, motions):
    # Orthographic coordinates used for the original scaffold comparisons.
    azimuth, elevation = np.deg2rad((25., 15.))
    x = xyz[:, 0] + MAGNIFICATION * motions[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2] + MAGNIFICATION * motions[:, 1]
    return np.column_stack((np.cos(azimuth)*x - np.sin(azimuth)*y,
                            np.sin(elevation)*(np.sin(azimuth)*x + np.cos(azimuth)*y) + np.cos(elevation)*z))


def cell_text(fig, x, y, s, size=8.3, weight="normal", align="left", **kw):
    return fig.text(x/WIDTH, y/fig.height_pt, s, fontsize=size, color=INK, fontweight=weight,
                    ha=align, va="center", **kw)


def rule(fig, x0, x1, y, color="black", lw=.38):
    fig.add_artist(Line2D([x0/WIDTH, x1/WIDTH], [y/fig.height_pt]*2, color=color,
                          linewidth=lw, linestyle=(0,(3,2)), transform=fig.transFigure, solid_capstyle="butt"))


def axes(fig, x, y, w, h):
    return fig.add_axes((x/WIDTH, y/fig.height_pt, w/WIDTH, h/fig.height_pt))


def error_field(ax, estimated, observed, members, scores, prefix):
    """Interpolate the joint errors along each element and its actual displacement gap."""
    err = scores[members]
    counts = np.clip(np.ceil(np.abs(ERROR_SCALE(err[:, 0])-ERROR_SCALE(err[:, 1]))*30),
                     1, 16).astype(int)
    for n in np.unique(counts):
        active = counts == n
        beam = members[active]
        s = np.linspace(0., 1., n+1)[None, :, None]
        paths = []
        for xy in (estimated, observed):
            a, b = xy[beam[:, 0], None], xy[beam[:, 1], None]
            paths.append(a + s*(b-a))
        pred, ref = paths
        edges = np.stack((pred[:, :-1], pred[:, 1:]), axis=2).reshape(-1, 2, 2)
        ribbons = np.stack((ref[:, :-1], ref[:, 1:], pred[:, 1:], pred[:, :-1]), axis=2).reshape(-1, 4, 2)
        mid = ((np.arange(n)+.5)/n)[None, :]
        e0, e1 = err[active, 0, None], err[active, 1, None]
        col = ERROR_PALETTE(ERROR_SCALE((e0+mid*(e1-e0)).ravel()))
        ax.add_collection(PolyCollection(ribbons, facecolors=col, edgecolors="none", alpha=.42,
                                         zorder=1, gid=f"{prefix}_gap_{n}"))
        ax.add_collection(LineCollection(edges, colors=col, linewidths=.66, capstyle="butt",
                                         zorder=3, gid=f"{prefix}_motion_{n}"))


def outline(ax, xy, members, color, lw, zorder, dash="solid", gid=None):
    ax.add_collection(LineCollection(xy[members], colors=color, linewidths=lw,
                                     linestyles=dash, capstyle="butt", zorder=zorder, gid=gid))


def format_eq(value):
    coefficient, exponent = format(float(value), ".2e").split("e")
    return "$" + coefficient + r"\times10^{" + str(int(exponent)) + "}$"


def table(fig, task, f, marker, y):
    is_forward = task == "forward"
    point = "J1361" if is_forward else "J497"
    names = [r"$U_x$", r"$U_z$", r"$R_y$"]
    if not is_forward:
        names += [r"$EI$", r"$K_{Uz}$", r"$S_z$"]
    value_x = np.linspace(164. if not is_forward else 200., 406. if not is_forward else 372., len(names))
    cell_text(fig, 9, y-5., "Model", size=8.7, weight="semibold")
    cell_text(fig, 94, y-5., f"Sag at {point} (mm)", size=8.4, weight="semibold", align="center")
    cell_text(fig, np.mean(value_x), y, "Whole-scaffold NRMSE (%)", size=8.4, weight="semibold", align="center")
    cell_text(fig, 466, y-5., "EQ", size=8.7, weight="semibold", align="center")
    for px, label in zip(value_x, names):
        cell_text(fig, px, y-10., label, size=8.4, align="center")
    rule(fig, 5, WIDTH-5, y-16.)
    labels_by_metric = {}
    reference_sag = -1000*f["reference"][marker, 1]
    for i, (model, name) in enumerate(zip(MODELS, NAMES)):
        iy = y-22.-i*10.6
        cell_text(fig, 9, iy, name, size=8.4)
        sag = -1000*f[model][marker, 1]
        sag_label = cell_text(fig, 94, iy, f"{sag:.2f}", size=8.4, align="center")
        if model == "reference":
            for px in [*value_x, 466]:
                cell_text(fig, px, iy, "—", size=7.8, align="center")
            continue
        labels_by_metric.setdefault("sag", []).append((model, abs(sag-reference_sag), sag_label))
        raw = list(f[model+"_motion_nrmse"])
        values = [f"{v:.3f}" for v in raw]
        if not is_forward:
            targets = f[model+"_target_nrmse"]
            raw.extend(targets)
            values += [format(v, fmt) for v, fmt in zip(targets, (".2f", ".2f", ".3f"))]
        for metric, (px, value, score) in enumerate(zip(value_x, values, raw)):
            label = cell_text(fig, px, iy, value, size=8.4, align="center")
            labels_by_metric.setdefault(str(metric), []).append((model, score, label))
        score = float(f[model+"_eq"])
        label = cell_text(fig, 466, iy, format_eq(score), size=8.4, align="center")
        labels_by_metric.setdefault("eq", []).append((model, score, label))
    return labels_by_metric



def projected_axes(fig, x, y, dx, dy, length, size):
    """Global directions in the scaffold view. Positions in points from top left."""
    from math import hypot
    from matplotlib.patches import Polygon, Circle
    from matplotlib.transforms import Affine2D
    transform = Affine2D().scale(1/72, -1/72).translate(0, fig.get_figheight()) + fig.dpi_scale_trans
    for u, v, colour in ((length, -.12069*length, "#ed1c24"), (dx,dy,"#00aeef"), (0,-length,"#8dc63f")):
        a, b = u/hypot(u,v), v/hypot(u,v)
        p, q = x+u, y+v
        fig.add_artist(Line2D([x,p-1.5*a], [y,q-1.5*b], color=colour, lw=.45, transform=transform))
        head = [(p,q),(p-3.3*a-1.6*b,q-3.3*b+1.6*a),(p-2.38*a,q-2.38*b),
                (p-3.3*a+1.6*b,q-3.3*b-1.6*a)]
        fig.add_artist(Polygon(head, facecolor=colour, edgecolor="none", transform=transform))
    fig.add_artist(Circle((x,y),1.22,color="#20272b",linewidth=0,transform=transform,zorder=4))
    for text, tx, ty in (("X", x+length+.95, y-.12069*length+3),
                         ("Y", x+dx-.8*size, y+dy+.7), ("Z", x-2.9, y-length-1.7)):
        fig.text(tx, ty, text, transform=transform, fontsize=size, fontstyle="italic",
                 fontfamily="serif", color="#20272b", va="baseline")


def highlight_best(labels_by_metric):
    """Mark each column minimum, including tied values, with a pale background."""
    for metric, entries in labels_by_metric.items():
        minimum = min(score for _, score, _ in entries)
        for model, score, label in entries:
            if score != minimum:
                continue
            tint = tuple(.8 + .2*c for c in colors.to_rgb(MODEL_COLORS[model]))
            label.set_fontweight("bold")
            label.set_color("black")
            value = label.get_text()
            if value.startswith("$") and value.endswith("$"):
                label.set_text(r"$\mathbf{" + value[1:-1] + "}$")
            label.set_bbox(dict(boxstyle="square,pad=.10", facecolor=tint, edgecolor="none"))
            label.set_gid(f"best-{metric}-{model}")


@plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                 "mathtext.fontset": "stix", "svg.hashsalt": "scaffold-three-dimensional",
                 "pdf.fonttype": 42, "svg.fonttype": "none"})
def make_figure(task, fields, out):
    f = {name.removeprefix(task+"_"): fields[name] for name in fields if name.startswith(task+"_")}
    assert f["layout"].item() == "layout_0789_lc5"
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT[task]/72), facecolor="white")
    fig.height_pt = HEIGHT[task]
    xyz = f["xyz"]
    beams, links = f["beams"], f["links"]
    assert np.allclose(np.ptp(xyz, axis=0), [13., .9, 9.5])
    assert len(beams) == 1168 and len(links) == 499
    marker_id = "J1361" if task == "forward" else "J497"
    marker = int(np.flatnonzero(f["joint_ids"] == marker_id).item())
    load = int(np.flatnonzero(f["joint_ids"] == "J1069").item())
    np.testing.assert_array_equal(f["points"], [load])
    ref = coordinates(xyz, f["reference"])
    all_positions = np.vstack([coordinates(xyz, fields[panel + "_" + m])
                               for panel in TASKS for m in MODELS])
    low, high = all_positions.min(axis=0), all_positions.max(axis=0)
    pad = (high - low) * .018
    top = HEIGHT[task] - 9.
    width = 151.
    height = 99.
    for i, (model, name) in enumerate(zip(MODELS, NAMES)):
        col, row = i % 3, i // 3
        left = 5 + col*166
        y = top - 117*row
        ax = axes(fig, left, y-104.5, width, height)
        ax.set(xlim=(low[0]-pad[0], high[0]+pad[0]),
               ylim=(low[1]-pad[1], high[1]+.63), aspect="equal")
        ax.axis("off")
        cell_text(fig, left+5, y-1, f"({chr(97+i)})  {name}", size=10., weight="semibold")
        pose = coordinates(xyz, f[model])
        prefix = f"{task}_{model}"
        outline(ax, pose, links, "#a6afb0", .34, 1, gid=prefix+"_links")
        if model == "reference":
            outline(ax, ref, beams, FEM, .48, 3, gid=prefix+"_reference")
            px, py = ref[load]
            arrow_top = py + .58 * (high[1] + .12 - py)
            ax.annotate("", xy=(px, py+.02), xytext=(px, arrow_top),
                        arrowprops=dict(arrowstyle="-|>", shrinkA=0, shrinkB=0,
                                        mutation_scale=6., linewidth=.85, color=LOAD), zorder=8)
            load_label = ax.annotate("1 kN", (px, arrow_top), xytext=(3., -4.2), textcoords="offset points",
                        fontsize=7.4, color=LOAD, va="center", zorder=8,
                        path_effects=[patheffects.withStroke(linewidth=1.5, foreground="white")])
        else:
            node_errors = score_at_joints(f["reference"], f[model], f["motion_mask"])
            valid = np.isfinite(node_errors[beams]).all(axis=1)
            outline(ax, pose, beams[~valid], "#a6afb0", .42, 1, gid=prefix+"_unscored")
            error_field(ax, pose, ref, beams[valid], node_errors, prefix)
            outline(ax, ref, beams, FEM, .235, 4, DASH, gid=prefix+"_reference")
        cx, cy = pose[marker]
        ax.scatter([cx], [cy], s=16., facecolor="none", edgecolor="#192933",
                   linewidth=.75, zorder=7, gid=prefix+"_joint_marker")
    labels_by_metric = table(fig, task, f, marker, top-229.)
    legend_y = 17.4
    cell_text(fig, 5, legend_y, r"Combined $U_x$, $U_z$, $R_y$ error (%)", size=8.2)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=ERROR_SCALE, cmap=ERROR_PALETTE),
                      cax=axes(fig, 130, legend_y-.3, 150, 4.4), orientation="horizontal",
                      ticks=(0, 5, 10, 25, 50, 100))
    cb.set_ticklabels(["0", "5", "10", "25", "50", "≥100"])
    cb.ax.tick_params(labelsize=7.5, length=1.6, width=.4, pad=.6)
    cb.outline.set_linewidth(.35)
    refline = Line2D([310/WIDTH, 326/WIDTH], [legend_y/fig.height_pt]*2, color=FEM,
                     linestyle=DASH, linewidth=.7, transform=fig.transFigure)
    fig.add_artist(refline)
    cell_text(fig, 330, legend_y, "FEM centreline", size=8.)
    fig.add_artist(Line2D([425/WIDTH], [legend_y/fig.height_pt], marker="o", linestyle="none",
                          color=INK, markerfacecolor="none", markeredgewidth=.75, markersize=3.8,
                          transform=fig.transFigure))
    cell_text(fig, 432, legend_y, marker_id, size=8.)
    from publication_fonts import style_plot
    style_plot(fig)
    highlight_best(labels_by_metric)
    projected_axes(fig, 158.55, 223.447, -9.07, -5.04, 16, 8.6)
    for ext in ("pdf", "svg", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if ext == "pdf" else {"Date":None} if ext == "svg" else {}
        target = out/f"scaffold_hierarchy_{task}.{ext}"
        if ext != "svg":
            fig.savefig(target, dpi=180, metadata=metadata)
            continue
        # Matplotlib's path effect outlines the whole label. Use SVG's native text stroke.
        effects = load_label.get_path_effects()
        load_label.set_path_effects([])
        load_label.set_gid("applied-load-value")
        try:
            fig.savefig(target, dpi=180, metadata=metadata)
        finally:
            load_label.set_gid(None)
            load_label.set_path_effects(effects)
        contents = target.read_text(encoding="utf-8")
        anchor = '<g id="applied-load-value">'
        if contents.count(anchor) != 1:
            raise ValueError("Missing live load annotation in the SVG export")
        contents = contents.replace(anchor, '<g id="applied-load-value" stroke="#ffffff" stroke-width="1.5" paint-order="stroke fill">')
        target.write_text(contents, encoding="utf-8")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.fields) as data:
        for task in TASKS:
            make_figure(task, data, args.out)


if __name__ == "__main__":
    main()
