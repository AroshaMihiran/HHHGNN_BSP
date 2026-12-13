"""Draw the 0789 ledger comparisons from the archived physical fields and scores.

Run python plot_ledger.py DATA_DIRECTORY FIGURE_DIRECTORY.
"""
from argparse import ArgumentParser
from pathlib import Path

import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


MODELS = ("GNN", "H", "HH", "HHH", "HHH+Phy")
TASKS = ("forward", "inverse")
DISPLAY = {"forward": "Forward prediction", "inverse": "Inverse reconstruction"}
STYLES = {
    "GNN": ("#606568", "o", (0, (4.0, 2.0))),
    "H": ("#cd741d", "s", (0, (2.0, 1.5))),
    "HH": ("#37834d", "D", (0, (3.3, 1.7))),
    "HHH": ("#7254a3", "^", (0, (5.0, 1.6, 1.0, 1.6))),
    "HHH+Phy": ("#255f91", "v", (0, (6.0, 1.6))),
}
REF_COLOR = "#191f23"
BOUNDARY = "#d0d5d3"
LOAD_COLOR = "#80552b"
METADATA = {"CreationDate": None, "ModDate": None}


def setup():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "text.color": "#242b2d", "axes.labelcolor": "#242b2d",
        "xtick.color": "#3f4749", "ytick.color": "#3f4749", "axes.edgecolor": "#526061",
        "axes.linewidth": .55, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.width": .55, "ytick.major.width": .55, "xtick.major.size": 2.8,
        "ytick.major.size": 2.8, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "0789-ledger-refinement", "path.simplify": False,
    })


class Study:
    def __init__(self, folder):
        def read(name, keys=()):
            table = pd.read_csv(folder / (name + ".csv"))
            assert not table.duplicated(list(keys)).any(), (name, keys)
            return table

        scales = json.loads((folder / "normalization.json").read_text("utf-8"))
        self.displacement_range = float(scales["uz_range_mm"])
        self.rigidity_range = float(scales["ei_range_knm2"])
        self.profile = read("ledger_profiles", ("task", "k", "model", "joint_id"))
        self.profile["error_mm"] = self.profile.uz_pred_mm - self.profile.uz_ref_mm
        self.metrics = read("ledger_metrics", ("task", "k", "model", "span"))
        self.metrics["span"] = self.metrics.span.astype(str)
        self.spans = read("ledger_spans", ("k", "span")).sort_values(["k", "x0_m"])
        self.points = read("ledger_points", ("k", "model"))
        self.ei = read("ledger_ei_profiles", ("k", "model", "span", "x0_m", "x1_m"))
        self.levels = sorted(self.spans.k.unique())
        assert self.levels == list(range(10))
        self.base = self.spans[self.spans.k.eq(0)].sort_values("x0_m")
        self.span_ids = self.base.span.astype(str).tolist()
        assert len(self.span_ids) == 9
        self.bounds = np.r_[self.base.x0_m, self.base.x1_m.iloc[-1]]
        np.testing.assert_allclose(self.base.x1_m.iloc[:-1], self.base.x0_m.iloc[1:], atol=1.e-5)
        self.xload = float(self.points.x_m.iloc[0])
        np.testing.assert_allclose(self.points.x_m, self.xload)
        for k in self.levels:
            span = self.spans[self.spans.k.eq(k)]
            np.testing.assert_array_equal(span.elements, self.base.elements.to_numpy() + k)
            np.testing.assert_allclose(span[["x0_m", "x1_m"]], self.base[["x0_m", "x1_m"]])
            point = self.points[self.points.k.eq(k)]
            assert set(point.model) == set(MODELS)
            np.testing.assert_allclose(point.kz_true, point.kz_true.iloc[0])
            np.testing.assert_allclose(point.fz_true, point.fz_true.iloc[0])
            profile = self.profile[self.profile.k.eq(k)]
            assert set(profile.task) == set(TASKS) and set(profile.model) == set(MODELS)
            truth = profile.groupby("joint_id").uz_ref_mm.agg(["min", "max", "size"])
            assert (truth["size"] == 10).all()
            np.testing.assert_allclose(truth["min"], truth["max"], rtol=1.e-8, atol=1.e-7)
            for task in TASKS:
                metrics = self.metrics[(self.metrics.k == k) & (self.metrics.task == task)]
                assert len(metrics) == len(MODELS) * (len(span) + 1)
                assert set(metrics.span) == (set(self.span_ids) | {"all"})
                assert metrics[["nrmse_pct", "nmae_pct"]].notna().all().all()
                assert np.all(metrics.eq_loss.dropna() >= 0)
            for model in MODELS:
                ei = self.ei[(self.ei.k == k) & self.ei.model.eq(model)]
                assert len(ei) == int(span.elements.sum()) and np.all(ei.x1_m > ei.x0_m)
                assert np.all(ei[["ei_ref_knm2", "ei_pred_knm2"]] > 0)

    def fields(self, task, k, model):
        p = self.profile
        return p[(p.task == task) & (p.k == k) & (p.model == model)].sort_values("x_m")


def model_line(ax, x, y, model, *, markers=True, identity=None, width=1.0):
    color, marker, ls = STYLES[model]
    return ax.plot(x, y, color=color, linestyle=ls, lw=width, marker=marker if markers else None,
                   ms=3., mfc="white", mec=color, mew=.65,
                   markevery=max(1, len(x)//10), gid=identity)[0]


def legend(fig, y, reference=False, *, reference_label="FEM", size=9, markers=True):
    handles = []
    if reference:
        handles.append(Line2D([], [], color=REF_COLOR, lw=1.2, label=reference_label))
    handles += [Line2D([], [], color=c, ls=ls, lw=1.2, marker=m if markers else None, ms=3.5, mfc="white",
                       mew=.72, label=name) for name, (c, m, ls) in STYLES.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51, y), ncols=len(handles),
               frameon=False, fontsize=size, handlelength=2.25, columnspacing=1.3,
               borderaxespad=0., handletextpad=.4)


def tidy(ax, grid=True):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(pad=2)
    if grid:
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, lw=.4, color="#d9dddb")


def limits(values, include_zero=False, margin=.065):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    assert len(values)
    lo, hi = float(values.min()), float(values.max())
    if include_zero:
        lo, hi = min(lo, 0.), max(hi, 0.)
    delta = hi - lo or max(abs(hi), 1.)
    return lo - margin*delta, hi + margin*delta


def signed_limits(values):
    hi = np.nanmax(np.abs(values)) * 1.06
    return (-hi, hi) if hi else (-.1, .1)


def common_nonnegative(axes, values):
    x = np.asarray(values)
    x = x[np.isfinite(x)]
    if not len(x):
        raise ValueError("No defined scores for ordinate")
    if x.min() > 0 and x.max()/x.min() >= 18:
        bottom, top = np.exp(limits(np.log(x), margin=.07))
        for ax in axes:
            ax.set_yscale("log")
            ax.set_ylim(bottom, top)
    else:
        for ax in axes:
            ax.set_ylim(0, x.max()*1.08 or 1.)


def ledger_axis(ax, study, show_x=True):
    tidy(ax, grid=False)
    ax.axhline(0, color="#939d9d", lw=.52, zorder=0)
    for x in study.bounds[1:-1]:
        ax.axvline(x, lw=.38, color=BOUNDARY, zorder=0)
    ax.axvline(study.xload, color=LOAD_COLOR, lw=.78, linestyle=(0, (1.4, 2.1)), zorder=1)
    ax.set_xlim(study.bounds[0], study.bounds[-1])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.tick_params(labelbottom=show_x)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def extend_axes(fig, name):
    """Use point units for the arrowheads so their size is independent of the data scale."""
    from matplotlib.path import Path as Path2D
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D, ScaledTranslation
    colour="#526061"
    tip = Path2D([(0.,0.),(-1.562,-.58),(-3.5,-1.568),(-4.701,-2.616),
                  (-3.755,0.),(-4.701,2.615),(-3.5,1.568),(-1.562,.579),(0.,0.),(0.,0.)],
                 [1,4,4,4,2,2,4,4,4,79])
    for ax in fig.axes:
        if ax.title.get_text():
            ax.set_title(ax.title.get_text(),pad=13.3,fontsize=ax.title.get_fontsize(),
                         weight="bold",fontfamily="DejaVu Serif")
        if ax._left_title.get_text():
            ax.set_title(ax._left_title.get_text(),loc="left",x=10./(ax.get_position().width*fig.get_figwidth()*72.),pad=10.4,
                         fontsize=ax._left_title.get_fontsize(),weight="bold",fontfamily="DejaVu Serif")
        for angle,(x,y) in ((0,(1,0)),(90,(0,1))):
            rotation=Affine2D().rotate_deg(angle)
            scale=Affine2D().scale(1/72.)+fig.dpi_scale_trans
            origin=ScaledTranslation(x,y,ax.transAxes)
            tr=rotation+scale+origin
            ax.add_line(Line2D([0,5.68],[0,0],color=colour,lw=.55,
                               solid_capstyle='butt',clip_on=False,transform=tr,zorder=6))
            ax.add_patch(PathPatch(tip,fc=colour,ec='none',clip_on=False,zorder=7,
                                   transform=Affine2D().translate(9.,0)+tr))



def save(fig, folder, name):
    from publication_fonts import style_plot
    style_plot(fig)
    extend_axes(fig,name)
    if name == "ledger_mesh_profiles":
        fig.axes[0].yaxis.label.set_fontfamily("DejaVu Serif")
    for ext, meta in (("pdf", METADATA), ("svg", {"Date": None})):
        fig.savefig(folder / f"{name}.{ext}", metadata=meta)
    plt.close(fig)


def profiles(study, folder):
    profile_page(study, folder, study.levels[:4], "ledger_mesh_profiles")
    profile_page(study, folder, study.levels[4:], "ledger_mesh_profiles_fine")


def profile_page(study, folder, levels, filename):
    height = 1.06 * len(levels) + 1.02
    fig, axes = plt.subplots(len(levels), 3, figsize=(7.22, height))
    fig.subplots_adjust(left=.103, right=.961, bottom=.50/height, top=1-.69/height,
                        hspace=.29, wspace=.29)
    legend(fig, 1-.025/height, markers=False)
    for col, name in enumerate(("FEM displacement (mm)", "Forward error (mm)", "Reconstruction error (mm)")):
        axes[0, col].set_title(name, weight="bold", fontsize=9.7)
    for row, k in enumerate(levels):
        ref = study.fields("forward", k, "GNN")
        axes[row, 0].plot(ref.x_m, ref.uz_ref_mm, color=REF_COLOR, lw=1.15, gid=f"reference_{k}")
        axes[row, 0].set_ylim(*limits(np.r_[study.profile.uz_ref_mm, -24.], True))
        axes[row, 0].set_ylabel("Initial $n_j$" if not k else f"$n_j+{k}$", fontsize=9.6,
                                weight="regular", labelpad=3)
        for col, task in enumerate(TASKS, start=1):
            ax = axes[row, col]
            for model in MODELS:
                data = study.fields(task, k, model)
                model_line(ax, data.x_m, data.error_mm, model, markers=False,
                           identity=f"{task}_{k}_{model}", width=1.0)
            ax.set_ylim(*signed_limits(study.profile.error_mm))
        for ax in axes[row]:
            ledger_axis(ax, study, row == len(levels)-1)
        axes[row, 0].set_yticks([-24, -16, -8, 0])
        for ax in axes[row, 1:]:
            ax.set_yscale("asinh", linear_width=2.)
            ax.set_yticks([-64, -8, 0, 8, 64], labels=["−64", "−8", "0", "8", "64"])
            ax.minorticks_off()
    fig.text(.54, .095/height, "Distance along the front ledger (m)", ha="center", fontsize=9.5)
    save(fig, folder, filename)


def convergence(study, folder):
    fig, axes = plt.subplots(2, 2, figsize=(7.20+6/72, 3.86))
    fig.subplots_adjust(left=.10*518.4/524.4, right=.983*518.4/524.4, bottom=.155, top=.835, hspace=.27, wspace=.29)
    legend(fig, .997)
    all_scores = study.metrics[study.metrics.span.eq("all")]
    for col, (metric, title) in enumerate([("nrmse_pct", "Vertical displacement NRMSE (%)"),
                                           ("eq_loss", "Equilibrium error")]):
        axes[0, col].set_title(title, weight="bold", fontsize=9.8, pad=5.)
        for row, task in enumerate(TASKS):
            ax = axes[row, col]
            for model in MODELS:
                vals = all_scores[(all_scores.task == task) & (all_scores.model == model)].sort_values("k")
                model_line(ax, vals.k, vals[metric], model, identity=f"{task}_{metric}_{model}")
            if col == 0:
                ax.set_ylabel(task.capitalize(), weight="bold", fontsize=10.)
            ax.set_xlim(-.18, 9.18)
            ax.set_xticks(study.levels)
            ax.tick_params(labelbottom=row == 1)
            tidy(ax)
    common_nonnegative(axes[:, 0], all_scores.nrmse_pct)
    common_nonnegative(axes[:, 1], all_scores.eq_loss)
    fig.text(.52, .022, "Additional beam elements per ledger span, $k$", ha="center", fontsize=10)
    save(fig, folder, "ledger_mesh_convergence")


def identification(study, folder):
    fig = plt.figure(figsize=(7.18+5/72, 6.32))
    rows = fig.add_gridspec(4, 1, left=.095*516.96/521.96, right=.982*516.96/521.96, bottom=.095, top=.911, hspace=.68)
    span_grid = rows[:3].subgridspec(3, 3, hspace=.68, wspace=.36)
    span_axes = [fig.add_subplot(cell) for cell in span_grid]
    point_grid = rows[3].subgridspec(1, 2, wspace=.34)
    legend(fig, .997, reference=True, reference_label="Reference")
    local = study.metrics[(study.metrics.task == "inverse") & (study.metrics.span != "all")]
    for i, (span, ax) in enumerate(zip(study.span_ids, span_axes)):
        for model in MODELS:
            frame = local[(local.model == model) & (local.span == span)].sort_values("k")
            model_line(ax, frame.k, frame.ei_relative_rms_pct, model, identity=f"ei_span_{span}_{model}")
        ax.set_xticks(study.levels)
        if i % 3 == 0:
            ax.set_ylabel("Relative RMS error\nin $EI$ (%)")
        ax.set_title(f"({chr(ord('a') + i)})  Span {span}", loc="left", weight="bold", fontsize=9.8, pad=3)
        tidy(ax)
    common_nonnegative(span_axes, local.ei_relative_rms_pct)
    for ax in span_axes:
        ax.set_yticks([1, 10, 100], labels=["1", "10", "100"])
    p = study.points
    true = p[p.model.eq("GNN")].sort_values("k")
    for cell, (stem, label, name) in zip(point_grid, (("kz", r"$K_z$ (kN/m)", "(j)  Stiffness at L29"),
                                                     ("fz", r"$S_z$ (kN)", "(k)  Net force at J1069"))):
        ax = fig.add_subplot(cell)
        ax.plot(true.k, true[stem+"_true"], lw=1.45, color=REF_COLOR, gid="reference_"+stem, zorder=5)
        for model in MODELS:
            fields = p[p.model.eq(model)].sort_values("k")
            model_line(ax, fields.k, fields[stem+"_pred"], model, identity=f"{stem}_{model}")
        ax.set_xticks(study.levels)
        ax.set_ylabel(label)
        ax.set_title(name, loc="left", weight="bold", fontsize=9.8, pad=3)
        ax.set_ylim(*limits(p[[stem+"_true", stem+"_pred"]].to_numpy(), margin=.12))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        tidy(ax)
    fig.text(.53, .025, "Mesh refinement, $k$ (additional elements per span)", ha="center", fontsize=10)
    save(fig, folder, "ledger_mesh_identification")


def eq_number(v):
    if pd.isna(v):
        return "—"
    if v == 0:
        return "0"
    if abs(v) < .001 or abs(v) >= 1.e4:
        mant, exp = f"{v:.2e}".split("e")
        return f"{mant}e{int(exp)}".replace("-", "−")
    return f"{v:.3g}"


def pct_number(v):
    if pd.isna(v):
        return "—"
    if 0 < v < .01:
        return f"{v:.2g}"
    if v >= 1000:
        return f"{v:.0f}"
    return f"{v:.2f}" if v < 10 else f"{v:.1f}"


def draw_fields(ax, study, task, k, *, error=False, show_x=True, markers=False):
    for model in MODELS:
        data = study.fields(task, k, model)
        if model == "GNN" and not error:
            ax.plot(data.x_m, data.uz_ref_mm, lw=1.4, color=REF_COLOR, zorder=5)
        model_line(ax, data.x_m, data.error_mm if error else data.uz_pred_mm, model,
                   markers=markers, width=.95)
    ledger_axis(ax, study, show_x)


def atlas_header(fig, title, subtitle):
    fig.text(.035, .966, title, ha="left", fontsize=16, weight="bold")
    fig.text(.036, .944, subtitle, ha="left", fontsize=9.1)
    legend(fig, .931, reference=True, reference_label="Reference", size=9.2, markers=False)


def overview_page(study, task):
    fig, axes = plt.subplots(10, 2, figsize=(8.27, 11.69), sharex=True, sharey="col")
    fig.subplots_adjust(top=.868, bottom=.070, left=.14, right=.975, wspace=.22, hspace=.25)
    atlas_header(fig, DISPLAY[task]+" along the loaded front ledger",
                 "Scaffold 0789   ·   Ledger F5   ·   1 kN downward at J1069 and self-weight")
    axes[0, 0].set_title("Vertical displacement (mm)", fontsize=11.0, weight="bold", pad=5)
    axes[0, 1].set_title("Signed displacement error (mm)", fontsize=11.0, weight="bold", pad=5)
    task_fields = study.profile[study.profile.task.eq(task)]
    limits_u = limits(task_fields[["uz_ref_mm", "uz_pred_mm"]], include_zero=True)
    limits_err = signed_limits(task_fields.error_mm)
    for k, (shape, error) in enumerate(axes):
        for ax, is_error in ((shape, False), (error, True)):
            draw_fields(ax, study, task, k, error=is_error, show_x=(k == 9))
            ax.set_ylim(*(limits_err if is_error else limits_u))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        y = shape.get_position().y0+shape.get_position().height/2.
        fig.text(.031, y, f"$n_j+{k}$" if k else "Initial $n_j$", fontsize=10, weight="regular", va="center")
    fig.text(.55, .036, "Distance along the ledger (m)", ha="center", fontsize=10)
    fig.text(.035, .012, "Error = model − FEM. Grey rules locate span boundaries. The dotted rule locates the transom load along the ledger.",
             fontsize=8.9)
    return fig


def draw_ei(ax, study, k):
    frame = study.ei[study.ei.k.eq(k)]
    # The property is constant on each child beam; vertical breaks denote its assigned or inferred jump.
    for model in MODELS:
        x = frame[frame.model.eq(model)].sort_values("x0_m")
        edges = np.r_[x.x0_m, x.x1_m.iloc[-1]]
        if model == "GNN":
            ax.stairs(x.ei_ref_knm2, edges, baseline=None, color=REF_COLOR, lw=1.3, zorder=5)
        color, _, ls = STYLES[model]
        ax.stairs(x.ei_pred_knm2, edges, baseline=None, color=color, linestyle=ls, linewidth=.9)
    ledger_axis(ax, study, show_x=True)
    common_nonnegative([ax], study.ei[["ei_ref_knm2", "ei_pred_knm2"]].to_numpy())


def value_style(model, best):
    if not best:
        return {"color": "black", "weight": "regular"}
    rgb = np.asarray(mpl.colors.to_rgb(STYLES[model][0]))
    return {"color": "black", "weight": "bold",
            "bbox": {"boxstyle": "square,pad=.07", "edgecolor": "none",
                     "facecolor": tuple(.80 + .20*rgb)}}


def metrics_grid(fig, study, task, k, left, width, bottom, height):
    """Place table columns at the actual plotted midpoints of their physical spans."""
    span = study.spans[study.spans.k.eq(k)]
    cols = left+width*((span.x0_m + span.x1_m)/2 - study.bounds[0])/(study.bounds[-1]-study.bounds[0])
    col_x = list(cols) + [.941]
    edges = list(left + width*(study.bounds-study.bounds[0])/(study.bounds[-1]-study.bounds[0]))
    ax = fig.add_axes([0, bottom, 1, height])
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.set_axis_off()
    keys = [("nrmse_pct", "NRMSE"), ("nmae_pct", "NMAE"), ("eq_loss", "EQ")]
    if task == "inverse":
        keys += [("ei_nrmse_pct", "EI NRMSE"), ("ei_nmae_pct", "EI NMAE")]
    index = study.metrics[(study.metrics.task == task) & (study.metrics.k == k)].set_index(["model", "span"])
    dy = 1. / (len(MODELS)*(len(keys)+.36)+2.3)
    ax.text(.026, 1-dy*.42, "Model", ha="left", weight="bold", fontsize=9)
    ax.text(left-.009, 1-dy*.42, "Metric", ha="right", weight="bold", fontsize=9)
    for x, sid, ne in zip(col_x[:-1], span.span, span.elements):
        ax.text(x, 1-dy*.42, f"Span {sid}", ha="center", fontsize=9, weight="bold")
        ax.text(x, 1-dy*1.22, f"{int(ne)} el.", ha="center", fontsize=8.4, color="#47525a")
    ax.text(col_x[-1], 1-dy*.42, "Ledger", ha="center", weight="bold", fontsize=9)
    ax.text(col_x[-1], 1-dy*1.22, f"{int(span.elements.sum())} el.", ha="center", fontsize=8.4, color="#47525a")
    ax.hlines(1-dy*1.53, .023, .987, linewidth=.65, color="#69726f")
    for x in [edges[0], edges[-1]]:
        ax.vlines(x, .01, 1-dy*1.53, lw=.43, color=BOUNDARY)
    for i, model in enumerate(MODELS):
        group_start = 1 - (2.23+i*(len(keys)+.36))*dy
        ax.text(.026, group_start, model, color=STYLES[model][0], fontsize=9, va="center", weight="bold")
        for j, (metric, lab) in enumerate(keys):
            y = group_start - j*dy
            ax.text(left-.009, y, lab, ha="right", va="center", fontsize=8.)
            for x, sid in zip(col_x, study.span_ids+["all"]):
                value = index.loc[(model, sid), metric]
                txt = eq_number(value) if metric == "eq_loss" else pct_number(value)
                lowest=index.xs(sid,level="span")[metric].min()
                wins=np.isfinite(value) and value==lowest
                ax.text(x, y, txt, ha="center", va="center", fontsize=8.25,
                        **value_style(model, wins))
        ax.hlines(group_start-(len(keys)-.43)*dy, .023, .987, color=BOUNDARY, linewidth=.4)


def point_grid(fig, study, k):
    ax=fig.add_axes([.028, .060, .946, .070])
    ax.set_axis_off()
    col = np.linspace(.37, .93, len(MODELS)+1)
    pts = study.points[study.points.k.eq(k)].set_index("model")
    for x, label in zip(col, ("Ref.", *MODELS)):
        color = STYLES[label][0] if label in STYLES else REF_COLOR
        ax.text(x, .89, label, ha="center", weight="bold", color=color, fontsize=8.8)
    for y, stem, title in ((.68, "kz", "L29 vertical stiffness (kN/m)"), (.26, "fz", "J1069 net vertical force (kN)")):
        ax.text(.0, y, title, fontsize=9.2)
        values = [pts.loc["GNN", stem+"_true"], *[pts.loc[m, stem+"_pred"] for m in MODELS]]
        departures=np.abs(np.asarray(values[1:])-values[0])
        def emphasis(i):
            if i>=0 and departures[i]==departures.min():
                return value_style(MODELS[i], True)
            return value_style(None, False)
        for i,(x,val) in enumerate(zip(col,values)):
            ax.text(x, y, f"{val:.3f}", ha="center", fontsize=8.8,**emphasis(i-1))
        ax.text(.0, y-.195, "Absolute relative error (%)", fontsize=8.5)
        ax.text(col[0], y-.195, "—", ha="center", fontsize=8.5)
        for i,(x, val) in enumerate(zip(col[1:], values[1:])):
            err = 100*abs(val-values[0])/abs(values[0])
            ax.text(x, y-.195, f"{err:.2f}", ha="center", fontsize=8.5,**emphasis(i))


def detail_page(study, task, k):
    fig = plt.figure(figsize=(8.27, 11.69))
    mesh_name = f"initial mesh + {k} {'element' if k==1 else 'elements'} per span" if k else "initial mesh"
    atlas_header(fig, f"{DISPLAY[task]} · {mesh_name}",
                 "Scaffold 0789   ·   Ledger F5   ·   Applied force 1 kN down at J1069   ·   Self-weight included")
    left, width = .157, .716
    if task == "forward":
        blocks = [(.76, .115, "Vertical displacement (mm)"), (.602, .115, "Signed vertical displacement error (mm)")]
        grid = (.104, .442)
    else:
        blocks = [(.797, .087, "Reconstructed vertical displacement (mm)"), (.675, .087, "Signed vertical displacement error (mm)"),
                  (.55, .087, "Flexural rigidity (kN m²)")]
        grid = (.135, .359)
    task_fields = study.profile[study.profile.task.eq(task)]
    for number, (bottom, height, title) in enumerate(blocks):
        ax = fig.add_axes([left, bottom, width, height])
        if number == 2:
            draw_ei(ax, study, k)
        else:
            draw_fields(ax, study, task, k, error=(number == 1), show_x=(number == len(blocks)-1))
            if number == 1:
                ax.set_ylim(*signed_limits(task_fields.error_mm))
            else:
                ax.set_ylim(*limits(task_fields[["uz_ref_mm","uz_pred_mm"]], include_zero=True))
        if ax.get_yscale() == "linear":
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_title(title, fontsize=9.7, loc="left", pad=3, weight="bold")
        if number == len(blocks)-1:
            ax.set_xlabel("Distance along the ledger (m)", fontsize=9.2, labelpad=2)
    metrics_grid(fig, study, task, k, left, width, *grid)
    if task == "inverse":
        point_grid(fig, study, k)
    footer = [
        "Highlights mark the smallest error for each quantity and location. EQ is the normalized equilibrium error.",
        f"Displacement NRMSE and NMAE (%) use all joints in each region and the initial ledger displacement range ({study.displacement_range:.3f} mm).",
    ]
    if task == "inverse":
        footer.extend([
            f"EI NRMSE and NMAE (%) use element lengths as weights and the initial ledger rigidity range ({study.rigidity_range:.5f} kN m²) as the divisor.",
            "Figure 15 uses the reference RMS rigidity of each span instead. The signed force at J1069 includes self-weight.",
        ])
    if study.metrics.loc[(study.metrics.task == task) & (study.metrics.k == k), "eq_loss"].isna().any():
        footer[0] += " A dash means no eligible equations."
    fig.text(.028, .014, "\n".join(footer), fontsize=8.1, linespacing=1.24)
    return fig


def atlas(study, folder):
    with PdfPages(folder/"ledger_mesh_atlas.pdf", metadata=dict(METADATA,Title="Mesh refinement of ledger F5 on scaffold 0789")) as pdf:
        for task in TASKS:
            fig = overview_page(study, task)
            pdf.savefig(fig)
            plt.close(fig)
            for k in study.levels:
                fig = detail_page(study, task, k)
                pdf.savefig(fig)
                plt.close(fig)


def main(data, output):
    setup()
    study = Study(data)
    output.mkdir(exist_ok=True, parents=True)
    profiles(study, output)
    convergence(study, output)
    identification(study, output)
    atlas(study, output)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    main(args.data, args.output)
