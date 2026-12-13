"""Draw the supplementary loaded-ledger profiles from the archived native-mesh joint fields.

Run python plot_heldout_ledger_profiles.py data output in Heldout_examples.
Requires NumPy and Matplotlib. Use the original case IDs, orientation and
in-plane deformation magnification from the companion full-field plates.
"""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np


CASES = ("layout_0496_lc3", "layout_0902_lc6", "layout_0306_lc7", "layout_0918_lc5")
MODELS = ("A1", "A7")
TASKS = ("forward", "inverse")
WIDTH, HEIGHT = 465., 405.
FEM_COLOUR = "#252c2e"
STYLES = {
    "FEM": dict(color=FEM_COLOUR, lw=1.25, linestyle="-"),
    "A1": dict(color="#606568", lw=1.10, linestyle=(0, (4.3, 2.2))),
    "A7": dict(color="#255f91", lw=1.25, linestyle=(0, (1.0, 1.8)), dash_capstyle="round"),
}
ARROW_PT_PER_KN = 7.5
LOAD_COLOUR = "#612c45"
MOTION_FACTOR = 20.


def get_ledger(field):
    """Use the largest applied live force, and follow a transom–ledger tie if necessary."""
    load = field["working_z_kN"] + field["impact_z_kN"]
    np.testing.assert_allclose(load, field["true_live_z_kN"], rtol=0, atol=1.e-8)
    peak_indices = np.flatnonzero(np.isclose(abs(load), max(abs(load)), atol=1.e-10, rtol=0))
    if len(peak_indices) != 1:
        raise ValueError("Peak applied load is not unique")
    peak = int(peak_indices[0])
    ends = field["beam_ends"]
    members = field["member_type"]
    ledger_element = np.char.startswith(members, "Ledger_")

    def incident_ledgers(node):
        return np.unique(members[ledger_element & np.any(ends == node, axis=1)])

    anchor = peak
    names = incident_ledgers(anchor)
    if not len(names):
        ties = field["link_ends"][field["link_type"] == "transom-ledger"]
        ties = ties[np.any(ties == peak, axis=1)]
        neighbours = np.unique(ties[ties != peak])
        anchors = [int(n) for n in neighbours if len(incident_ledgers(n))]
        if len(anchors) != 1:
            raise ValueError("The load has no unique connected ledger")
        anchor = anchors[0]
        names = incident_ledgers(anchor)
        np.testing.assert_allclose(field["xyz"][anchor], field["xyz"][peak], atol=1.e-6)
        np.testing.assert_allclose(field["fem_motion"][anchor, 1], field["fem_motion"][peak, 1], atol=1.e-8)
    if len(names) != 1:
        raise ValueError("The loaded crossing belongs to more than one ledger")

    name = names[0]
    edges = ends[members == name]
    nodes = np.unique(edges)
    nodes = nodes[np.argsort(field["xyz"][nodes, 0])]
    physical_edges = {tuple(sorted(pair)) for pair in edges}
    ordered_edges = {tuple(sorted(pair)) for pair in zip(nodes[:-1], nodes[1:])}
    assert physical_edges == ordered_edges
    assert np.all(field["forward_mask"][nodes, 1])
    assert np.all(np.diff(field["xyz"][nodes, 0]) > 0)
    return name, peak, anchor, nodes


def add_label(fig, x, y, label, size, **kwargs):
    fig.text(x/WIDTH, y/HEIGHT, label, fontsize=size, va="center",
             ha=kwargs.pop("ha", "left"), **kwargs)


def axes_at(fig, x, y, w, h):
    return fig.add_axes([x/WIDTH, y/HEIGHT, w/WIDTH, h/HEIGHT])


def reference_drawing(fig, center, field, ledger_name, peak):
    """Draw the complete FEM framing with one highlighted ledger and one force."""
    x0, y0, w, h = 1., center-33, 111., 62.
    ax = axes_at(fig, x0, y0, w, h)
    ax.set(xlim=(0,w), ylim=(0,h), aspect="equal")
    ax.set_axis_off()

    xyz = field["xyz"].copy()
    xyz[:, [0, 2]] += MOTION_FACTOR * field["fem_motion"][:, :2]
    az, el = np.deg2rad((25., 15.))
    xy = np.column_stack((xyz[:,0]*np.cos(az)-xyz[:,1]*np.sin(az),
                          (xyz[:,0]*np.sin(az)+xyz[:,1]*np.cos(az))*np.sin(el)+xyz[:,2]*np.cos(el)))
    arrow_length = -ARROW_PT_PER_KN * field["true_live_z_kN"][peak]
    assert arrow_length > 0
    # One scale per scaffold. Allow room for the physical load arrow as well.
    for_plot = np.ptp(xy, axis=0)
    scale = min((w-8)/for_plot[0], (h-7)/for_plot[1])
    xy *= scale
    tail = xy[peak] + [0., arrow_length]
    hi = np.maximum(xy.max(axis=0), tail)
    lo = xy.min(axis=0)
    if (hi-lo)[1] > h-4:
        scale2 = min((h-4)/((hi-lo)[1]+.2), (h-4-arrow_length)/max(xy[peak,1]-lo[1],1.e-6))
        xy *= scale2
    tail = xy[peak] + [0., arrow_length]
    hi = np.maximum(xy.max(axis=0), tail)
    lo = xy.min(axis=0)
    xy += (np.array([w,h])-hi-lo)/2
    assert xy.min() >= 0 and (xy.max(axis=0) <= [w,h]).all()
    assert xy[peak,1]+arrow_length <= h

    ends = field["beam_ends"]
    ledger = field["member_type"] == ledger_name
    front = (field["xyz"][ends, 1] == field["xyz"][:,1].min()).all(axis=1)
    for mask,colour,lw in ((~ledger&~front,"#c5c9c8",.39),
                           (~ledger&front,"#9da5a4",.46),
                           (ledger,FEM_COLOUR,1.20)):
        ax.add_collection(LineCollection(xy[ends[mask]],colors=colour,linewidths=lw,capstyle="round"))
    x,y=xy[peak]
    head=min(3.0,arrow_length*.4)
    # Tip at the joint, tail exactly proportional to the load in kN.
    ax.plot([x,x],[y+head*.75,y+arrow_length],color="white",lw=2.2,solid_capstyle="butt",zorder=5)
    ax.plot([x,x],[y+head*.75,y+arrow_length],color=LOAD_COLOUR,lw=1.,solid_capstyle="butt",zorder=6)
    ax.add_patch(Polygon([[x,y],[x-1.9,y+head],[x+1.9,y+head]],facecolor=LOAD_COLOUR,
                         edgecolor="white",lw=.28,zorder=7))


def vertical_axis(curves):
    low = min(v.min() for v in curves)
    high = max(v.max() for v in curves)
    step = next(s for s in (5,10,20,25,50,100,200,500) if (high-low)/s <= 3.6)
    low -= (high-low)*.06
    high += (high-low)*.07
    return (low,high), np.arange(np.ceil(low/step),np.floor(high/step)+1)*step


def ledger_errors(field, nodes, task):
    """Vertical RMSE in mm, weighting every distinct joint of this ledger equally."""
    fem = np.asarray(field['fem_motion'][nodes, 1], dtype=np.float64)
    return {model: float(1000*np.sqrt(np.mean(np.square(
        np.asarray(field[f'{task}_motion_{model}'][nodes, 1], dtype=np.float64)-fem))))
            for model in MODELS}


def profile_axes(fig, center, x0, field, nodes, peak_ledger, task, limits, ticks, case, last, errors):
    ax = axes_at(fig,x0,center-30.,138.,66.)
    x = field["xyz"][nodes,0]-field["xyz"][nodes[0],0]
    fem = 1000.*field["fem_motion"][nodes,1]
    ax.plot(x,fem,**STYLES["FEM"],gid=case+"_"+task+"_FEM")
    for m in MODELS:
        ax.plot(x,1000.*field[f"{task}_motion_{m}"][nodes,1],**STYLES[m],
                gid=case+"_"+task+"_"+m)
    ax.plot(field["xyz"][peak_ledger,0]-field["xyz"][nodes[0],0],
            1000.*field["fem_motion"][peak_ledger,1],marker="o",ms=3.5,mfc="white",
            mec=FEM_COLOUR,mew=.8,ls="none",zorder=6,gid=case+"_"+task+"_load")
    ax.set(xlim=(-.15,14.),ylim=limits,yticks=ticks,xticks=[0.,4.,8.,12.])
    ax.set_axisbelow(True)
    ax.yaxis.grid(True,color="#dadddb",lw=.4)
    for k in ("top","right","left"):
        ax.spines[k].set_visible(False)
    ax.spines["bottom"].set_color("#9ba29f")
    ax.spines["bottom"].set_linewidth(.5)
    ax.tick_params(axis="both",labelsize=7.9,width=.5,color="#9ba29f",length=2.2,pad=2.)
    ax.tick_params(axis="y",length=0,labelleft=(task=="forward"))
    ax.tick_params(axis="x",labelbottom=last)


def legend(fig):
    y = 391.
    for x,model,name in ((4.,"FEM","FEM"),(68.,"A1","GNN"),(132.,"A7","HHH+Phy")):
        fig.add_artist(Line2D([x/WIDTH,(x+18)/WIDTH],[y/HEIGHT]*2,
                              transform=fig.transFigure,**STYLES[model]))
        add_label(fig,x+22,y,name,8.8)
    x = 227.
    fig.add_artist(Line2D([x/WIDTH],[y/HEIGHT],ls="none",marker="o",ms=3.5,mfc="white",
                          mec=FEM_COLOUR,mew=.8,transform=fig.transFigure))
    add_label(fig,x+7,y,"FEM at largest applied load",8.8)


def draw(folder, output):
    mpl.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","STIXGeneral","DejaVu Serif"],
                         "font.size":9, "text.color":FEM_COLOUR, "ytick.color":FEM_COLOUR,
                         "xtick.color":FEM_COLOUR, "pdf.fonttype":42,"svg.fonttype":"none",
                         "svg.hashsalt":"heldout-ledger-profiles","path.simplify":False})
    fig=plt.figure(figsize=(WIDTH/72, HEIGHT/72),facecolor="white")
    legend(fig)
    add_label(fig,2,369,"Loaded ledger",10.4,weight="bold")
    for x,title in ((218.,"Forward prediction"),(387.,"Inverse reconstruction")):
        add_label(fig,x,369.,title,10.4,weight="bold",ha="center")
    add_label(fig,121.,195.,"Vertical displacement (mm)",9.2,rotation=90,ha="center")
    add_label(fig,302.,7.2,"Distance along ledger (m)",9.2,ha="center")
    audit=[]
    for i,case in enumerate(CASES):
        with np.load(folder/f"fields_{case}.npz",allow_pickle=False) as field:
            name,peak,anchor,nodes=get_ledger(field)
            center=313.-85.*i
            layout=case.split("_")[1]
            side,level=name.split("_")[1][0],name.split("_")[1][1:]
            side="back" if side=="B" else "front"
            add_label(fig,2.,center+31.,f"({chr(97+i)})  {layout}, {side} ledger {level}",8.7)
            reference_drawing(fig,center,field,name,peak)
            keys=["fem_motion"]+[f"{t}_motion_{m}" for t in TASKS for m in MODELS]
            limits,ticks=vertical_axis([1000*field[k][nodes,1] for k in keys])
            errors = {task: ledger_errors(field, nodes, task) for task in TASKS}
            for task,x in zip(TASKS,(149.,318.)):
                profile_axes(fig,center,x,field,nodes,anchor,task,limits,ticks,case,i==3,errors[task])
            audit.append(dict(case=case,ledger=name,ledger_joints=len(nodes),
                              load_joint=field["joint_ids"][peak],ledger_joint=field["joint_ids"][anchor],
                              load_x_m=field["xyz"][peak,0],applied_down_kN=-field["true_live_z_kN"][peak],
                              y_min_mm=limits[0],y_max_mm=limits[1],
                              **{k+"_at_arrow_mm":1000.*field[k][anchor,1] for k in keys},
                              **{f'{t}_{m}_ledger_vertical_RMSE_mm':v
                                 for t in TASKS for m,v in errors[t].items()}))

    output.mkdir(parents=True,exist_ok=True)
    name=output/"heldout_ledger_profiles"
    fig.savefig(name.with_suffix(".svg"),metadata={"Date":None})
    fig.savefig(name.with_suffix(".pdf"),metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    with (output/"heldout_ledger_profiles_audit.csv").open("w",encoding="utf8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fields",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    draw(args.fields,args.output)
