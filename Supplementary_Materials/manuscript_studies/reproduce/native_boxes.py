"""Plot original-mesh case NRMSE and normalized equilibrium.

From the paper directory: python reproduce/native_boxes.py data figures
"""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd


MODELS = {
    "1": ("GNN", "#606568"),
    "3": ("H", "#cd741d"),
    "4": ("HH", "#37834d"),
    "5": ("HHH", "#7254a3"),
    "7": ("HHH+Phy", "#255f91"),
}
# A common scale permits direct comparisons between the forward motion panels.
MOTION_AXIS = ((.0045, 6.), (.01,.1,1), ("0.01","0.1","1"))
RIGIDITY_AXIS = ((.9, 14.), (1,3,10), ("1","3","10"))
PANELS = {
    "forward": [
        ("Uz", "Vertical motion", "NRMSE (%)", *MOTION_AXIS),
        ("Ux", "Horizontal motion", "NRMSE (%)", *MOTION_AXIS),
        ("Ry", "Rotation", "NRMSE (%)", *MOTION_AXIS),
        ("EQ", "Equilibrium", "EQ", (2e-6,.14), (1e-5,1e-3,1e-1), ("10⁻⁵","10⁻³","10⁻¹")),
    ],
    "inverse": [
        ("EI", "Flexural rigidity", "NRMSE (%)", *RIGIDITY_AXIS),
        ("KUz", "Vertical spring stiffness", "NRMSE (%)", (2.3,32), (3,10,30), ("3","10","30")),
        ("Sz", "Vertical net force", "NRMSE (%)", (.003,4.2), (.01,.1,1), ("0.01","0.1","1")),
        ("EQ", "Equilibrium", "EQ", (.003,.11), (.005,.02,.08), ("0.005","0.02","0.08")),
    ],
}


def axis_arrow(ax):
    """Draw an extended, arrow-ended axis in physical points."""
    from matplotlib.path import Path as PlotPath
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D
    ax.spines["bottom"].set_visible(False)
    width = ax.get_position().width * ax.figure.get_figwidth() * 72
    transform = Affine2D().scale(1 / width, 1 / (ax.get_position().height * ax.figure.get_figheight() * 72)) + ax.transAxes
    ax.plot([0, width+5.68], [0, 0], transform=transform, clip_on=False,
            color="#525957", lw=.55, solid_capstyle="projecting", zorder=4)
    tip = width + 9
    vertices = [(tip,0), (tip-1.562,-.579), (tip-3.500,-1.568), (tip-4.701,-2.616),
                (tip-3.755,0), (tip-4.701,2.616), (tip-3.500,1.568), (tip-1.562,.579), (tip,0)]
    codes = [PlotPath.MOVETO] + [PlotPath.CURVE4]*3 + [PlotPath.LINETO]*2 + [PlotPath.CURVE4]*3
    ax.add_patch(PathPatch(PlotPath(vertices,codes), transform=transform, facecolor="#525957",
                           edgecolor="none", clip_on=False, zorder=4.1))


def draw(data, output):
    scores = pd.concat([pd.read_csv(data / "normalized_native_cases.csv.gz"),
                        pd.read_csv(data / "vertical_spring_case_errors.csv.gz")], ignore_index=True)
    case = pd.read_csv(data / "controlled_0789_case_errors.csv").set_index(["task","model","target"], verify_integrity=True)
    assert len(case) == 40
    ranges = pd.read_csv(data / "split_accuracy.csv").query("split == 'test'").set_index(["task","model","target"], verify_integrity=True)
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "font.size": 9.5, "axes.linewidth": .55, "axes.edgecolor": "#525957",
        "text.color": "#263331", "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "scaffold-case-distributions",
    })
    # The manuscript artboard includes room for the arrow after the last panel.
    width_fraction = 507.6 / 516.6
    fig = plt.figure(figsize=(516.6/72, 4.55))
    grid = fig.add_gridspec(2, 4, left=.115*width_fraction, right=.985*width_fraction, bottom=.09, top=.82, wspace=.31,
                            hspace=.96)
    summaries = []
    case_locations = []
    for row, (task, n, models) in enumerate([("forward", 1393, "13457"), ("inverse", 1418, "13457")]):
        title_y = (.958, .472)[row]
        title = ("(a)   Forward response", "(b)   Inverse identification")[row]
        fig.text(.018*width_fraction, title_y, title, fontsize=12, weight="bold", va="top")
        for col, (metric, title, unit, limits, ticks, labels) in enumerate(PANELS[task]):
            ax = fig.add_subplot(grid[row, col])
            ax.set_xscale("log")
            case_values = []
            for i, suffix in enumerate(models):
                identifier = "M" + suffix
                frame = scores[scores.task.eq(task) & scores.model.eq(identifier) & scores.component.eq(metric)]
                values = frame.value.to_numpy()
                assert frame.case.nunique() == len(values) == n
                assert np.isfinite(values).all() and limits[0] < values.min() <= values.max() < limits[1]
                low, q1, med, q3, high = np.percentile(values, (5, 25, 50, 75, 95))
                color = MODELS[suffix][1]
                y = len(models)-1-i
                ax.bxp([dict(med=med, q1=q1, q3=q3, whislo=low, whishi=high, fliers=[])],
                       positions=[y], widths=.54, vert=False, showfliers=False, patch_artist=True,
                       manage_ticks=False, boxprops=dict(edgecolor=color, facecolor=mpl.colors.to_rgba(color, .26), lw=.9),
                       whiskerprops=dict(color=color, lw=.85), capprops=dict(color=color, lw=.8),
                       medianprops=dict(color="#172324", lw=1.15))
                tails = values[(values < low) | (values > high)]
                jitter = np.random.default_rng(237+i).uniform(-.16, .16, len(tails))
                ax.scatter(tails, y+jitter, s=1.15, color="#768080", alpha=.55, linewidths=0)
                point = case.loc[(task,identifier,metric)]
                scale = 1.0
                if metric != "EQ":
                    bounds = ranges.loc[(task,identifier,metric)]
                    scale = (bounds.FEM_max - bounds.FEM_min) / 100
                plotted = float(point.rmse_or_eq) / scale
                assert np.isfinite(plotted) and limits[0] < plotted < limits[1], (task,identifier,metric,plotted)
                case_values.append(plotted)
                case_locations.append(dict(task=task, model=identifier, target=metric, test_cases=n, rmse_or_eq=point.rmse_or_eq,
                                           plotted_value=plotted, test_median=med, percent_at_or_below=100*np.mean(values <= plotted),
                                           marker_shown=True))
                summaries.append(dict(task=task, model=identifier, metric=metric, n=n, p05=low,
                                      q1=q1, median=med, q3=q3, p95=high))
            # Use the same fixed model order and logarithmic scale as the boxes.
            ys = np.arange(len(models))[::-1]
            line, = ax.plot(case_values, ys, color="#29363b", lw=.64, zorder=4)
            line.set_gid(f"case-profile-{task}-{metric}")
            markers = ax.scatter(case_values, ys, marker="D", s=10.125, facecolor="white",
                                 edgecolor="#141a1a", linewidth=.8, zorder=5)
            markers.set_gid(f"point-load-{task}-{metric}")
            ax.set_title(title, fontsize=10, pad=6)
            ax.set_ylim(-.54, len(models)-.43)
            ax.set_yticks(np.arange(len(models))[::-1], [MODELS[m][0] for m in models])
            ax.set_xlim(*limits)
            ax.set_xticks(ticks, labels)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.tick_params(axis="y", length=0, labelleft=(col == 0), pad=4, labelsize=9.2)
            ax.tick_params(axis="x", length=2.4, pad=2, labelsize=8.8)
            ax.set_xlabel(unit, fontsize=9, labelpad=3)
            ax.spines[["top", "left", "right"]].set_visible(False)
            axis_arrow(ax)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#dce0dd", lw=.42)
    summary = pd.DataFrame(summaries)
    keys = ["task", "model", "metric"]
    assert len(summary)==40 and summary.n.eq(summary.task.map({"forward":1393,"inverse":1418})).all()
    output.mkdir(parents=True, exist_ok=True)
    from publication_fonts import style_plot
    style_plot(fig)
    for ext in ("pdf", "svg"):
        fig.savefig(output/f"native_boxes.{ext}", facecolor="white")
    plt.close(fig)
    summary.to_csv(output/"native_box_quantiles.csv", index=False)
    pd.DataFrame(case_locations).to_csv(output/"controlled_0789_box_positions.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.data, args.output)
