"""Draw the forward response and inverse reconstruction for the same held-out scaffold.

Rebuild from the packaged fields: python plot_scaffold_examples.py --fields scaffold_example_fields.npz --out OUTPUT
Generate the figure inputs with case_figures.py. The packaged joint IDs align
both forward and reconstructed fields with the same controlled-load FEM movements.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, cm
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
import numpy as np

from journal_scaffold_elevations import MAGNIFICATION as EXAGGERATION, make_figure


MODELS = {"forward": ["A1", "A3", "A4", "A5", "A7"], "inverse": ["A1", "A3", "A4", "A5", "A7"]}
NAMES = {"A1":"GNN", "A3":"H", "A4":"HH", "A5":"HHH", "A7":"HHH+Phy"}
MOTION = ("Ux", "Uz", "Ry")
IDENTIFIED = (("EI", "beam"), ("KUz", "link"), ("Sz", "force"))
CASES = dict.fromkeys(MODELS, "layout_0789_lc5")
PALETTE = colors.LinearSegmentedColormap.from_list("motion_error", ["#64869f", "#8bb2b2", "#d4d2a4", "#e7a666", "#bb6143", "#792f32"])
NORM = colors.PowerNorm(gamma=0.5, vmin=0, vmax=100, clip=True)
FEM = "#343d42"


def scoring_fields(raw, scores, split_accuracy):
    """Use physical quantities, original component masks, and the published test ranges."""
    limits = split_accuracy.loc[split_accuracy.split.eq("test")].groupby(["task", "target"])
    assert limits[["FEM_max", "FEM_min"]].nunique().eq(1).all().all()
    widths = limits.FEM_max.first() - limits.FEM_min.first()
    mask = raw["forward_mask"]
    truth = raw["fem_motion"]
    fields = {}
    for task, models in MODELS.items():
        fields[task+"_motion_mask"] = mask
        for model in models:
            prefix = task+"_"+model
            motion = raw[task+"_motion_"+model]
            if task == "forward":
                np.testing.assert_array_equal(motion[mask], raw["forward_direct_"+model][mask])
            # Both tasks compare motions on the same observable coordinates. Convert SI to mm/mrad.
            fields[prefix+"_motion_nrmse"] = np.array([
                100 * rmse(1000 * (motion[mask[:, i], i] - truth[mask[:, i], i])) / widths["forward", key]
                for i, key in enumerate(MOTION)])
            if task == "inverse":
                direct_errors = []
                for key, group in IDENTIFIED:
                    rows = raw[group+"_mask"][:, 1]
                    delta = raw["inverse_"+group+"_"+model][rows, 1] - raw["fem_"+group][rows, 1]
                    direct_errors.append(100 * rmse(delta) / widths[task, key])
                fields[prefix+"_target_nrmse"] = np.array(direct_errors)
                rho = np.vstack([raw["inverse_group_rho_"+model], raw["inverse_node_rho_"+model]])
            else:
                rho = raw["forward_rho_"+model]
            eq = scores.loc[(task, model), "eq"]
            np.testing.assert_allclose(np.nansum(np.nanmean(rho.astype(float)**2, axis=0)), eq, rtol=1e-6)
            fields[prefix+"_eq"] = np.asarray(eq)
    return fields


def rmse(d):
    return np.sqrt(np.mean(d**2, axis=0))


def nodal_score(pred, reference, mask):
    scale = np.array([rmse(reference[rows, i]) for i, rows in enumerate(mask.T)])
    assert (scale > 0).all()
    terms = np.where(mask, ((pred - reference) / scale)**2, 0)
    count = mask.sum(axis=1)
    mean = np.full(len(pred), np.nan)
    np.divide(terms.sum(axis=1), count, out=mean, where=count > 0)
    return 100 * np.sqrt(mean)


def project(xyz, response):
    # Use the same azimuth and elevation as the worked FEM scaffold figure.
    # Only in-plane translations are predicted or reconstructed here.
    x=xyz[:,0]+EXAGGERATION*response[:,0]
    y=xyz[:,1]
    z=xyz[:,2]+EXAGGERATION*response[:,1]
    az,el=np.deg2rad([25,15])
    return np.column_stack((np.cos(az)*x-np.sin(az)*y,
                            np.sin(az)*np.sin(el)*x+np.cos(az)*np.sin(el)*y+np.cos(el)*z))


def strokes(ax, vertices, ends, **kwargs):
    ax.add_collection(LineCollection(vertices[ends], **kwargs))


def color_members(ax, pred, truth, beams, values):
    # Subdivide only where the scalar gradient crosses perceptible palette intervals.
    ev = values[beams]
    subdivisions = np.clip(np.ceil(np.abs(NORM(ev[:,0]) - NORM(ev[:,1]))*24), 1, 12).astype(int)
    for count in np.unique(subdivisions):
        enabled = subdivisions == count
        pair = beams[enabled]
        scalar = ev[enabled]
        coordinate = np.linspace(0,1,count+1)[None,:,None]
        def interpolate(nodes):
            a, b = nodes[pair[:,0],None,:], nodes[pair[:,1],None,:]
            return a + coordinate*(b-a)
        forecast, truth_field = interpolate(pred), interpolate(truth)
        segment = np.stack([forecast[:,:-1],forecast[:,1:]], axis=2).reshape(-1,2,2)
        strips = np.stack([truth_field[:,:-1],truth_field[:,1:],forecast[:,1:],forecast[:,:-1]],axis=2).reshape(-1,4,2)
        middle = ((np.arange(count)+.5)/count)[None,:]
        e = scalar[:,0,None] + middle * (scalar[:,1]-scalar[:,0])[:,None]
        shade = PALETTE(NORM(e.ravel()))
        ax.add_collection(PolyCollection(strips, facecolors=shade, edgecolors="none",alpha=.52, zorder=2))
        ax.add_collection(LineCollection(segment,colors=shade,linewidths=.90, capstyle="butt",zorder=3))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--fields",type=Path,required=True,help="Packaged scaffold_example_fields.npz.")
    parser.add_argument("--task",choices=tuple(MODELS),help="Render only the requested task.")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Serif","pdf.fonttype":42,"svg.fonttype":"none"})
    with np.load(args.fields) as fields:
        for task in ([args.task] if args.task else MODELS):
            make_figure(task,fields,args.out)
