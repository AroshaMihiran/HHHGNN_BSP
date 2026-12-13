"""Replot the first numbered Kao Jue–Kao Jue specimen in each OSHC test.

From the manuscript directory:
    python reproduce/lashing_test_fits.py data/oshc_lashing_curves.csv figures

See extract_oshc_lashing.py for the report, calibration and marker extraction.
The dashed segments use the printed fits within their respective source domains.
"""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

WIDTH, HEIGHT = 466, 155
MEASURED, FIT, INK = "#34444A", "#A54A36", "#202020"


def render(coordinates, output):
    sets = {"slip_full": [], "slip_initial": [], "rotation": []}
    with coordinates.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            assert row["test"] == "1"
            data = sets[row["panel"]]
            assert int(row["point"]) == len(data) + 1
            data.append((float(row["x"]), float(row["y"])))
    assert [len(sets[name]) for name in sets] == [96, 43, 121]

    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
        "font.size": 9.1, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": INK, "axes.linewidth": .65, "xtick.color": INK,
        "ytick.color": INK, "svg.fonttype": "none", "pdf.fonttype": 42,
        "svg.hashsalt": "oshc-lashing-test-fits", "path.simplify": False,
        "lines.solid_capstyle": "round", "lines.dash_capstyle": "butt",
    })
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    specs = [
        (39, "(a)  Vertical loading", "Machine displacement (mm)", "Load (kN)",
         "slip_full", "slip_initial", .066, [0, 10, 20, 30, 40, 50], [0, .5, 1, 1.5]),
        (279, "(b)  Rotation toward the tie", "Joint rotation (rad)", "Moment (kN·m)",
         "rotation", "rotation", .121, [0, .1, .2, .3, .4, .5], [0, .02, .04, .06]),
    ]
    for left, title, xlabel, ylabel, trace, fit_range, slope, xticks, yticks in specs:
        ax = fig.add_axes([left / WIDTH, 43 / HEIGHT, 176 / WIDTH, 88 / HEIGHT])
        x, y = zip(*sets[trace])
        ax.plot(x, y, color=MEASURED, lw=.68, marker="o", ms=1.8,
                markeredgewidth=0, zorder=3)
        end = max(x for x, _ in sets[fit_range])
        ax.plot([0, end], [0, slope * end], color=FIT, lw=1.25,
                linestyle=(0, (4.0, 2.4)), zorder=4)
        ax.set(xticks=xticks, yticks=yticks, xlim=(0, xticks[-1]),
               ylim=(0, yticks[-1]), xlabel=xlabel, ylabel=ylabel)
        for axis in [ax.xaxis, ax.yaxis]:
            axis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(direction="out", length=2.7, width=.6, pad=2.5, labelsize=8.7)
        ax.xaxis.labelpad = 3.0
        ax.yaxis.labelpad = 3.2
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D4D4D4", lw=.38)
        fig.text((left - 37) / WIDTH, 144 / HEIGHT, title, fontsize=11.1,
                 fontweight="bold", ha="left")

    trace_key = Line2D([], [], color=MEASURED, lw=.68, marker="o", ms=2.4,
                       markeredgewidth=0)
    slope_key = Line2D([], [], color=FIT, lw=1.25, linestyle=(0, (4, 2.4)))
    fig.legend([trace_key, slope_key], ["Test 1", "Linear fit"],
               loc="lower center", bbox_to_anchor=(.5, -.003), ncol=2,
               frameon=False, handlelength=2.4, columnspacing=2.0, handletextpad=.6,
               borderaxespad=0, borderpad=0, fontsize=9.2)

    output.mkdir(parents=True, exist_ok=True)
    title = "Load–displacement and moment–rotation response of lashed Kao Jue poles"
    from publication_fonts import style_plot
    style_plot(fig)
    for suffix, metadata in [("pdf", {"Title": title, "CreationDate": None, "ModDate": None}),
                             ("svg", {"Title": title, "Date": None})]:
        fig.savefig(output / f"lashing_test_fits.{suffix}", metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("coordinates", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    render(args.coordinates, args.output)
