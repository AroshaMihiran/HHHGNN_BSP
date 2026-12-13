"""Draw three-dimensional scaffold comparisons from the native joint fields.

python plot_heldout_examples.py FIELD_DIRECTORY OUTPUT_DIRECTORY
All panels use the original orthographic camera: 25 degrees azimuth and 15 degrees elevation.
Lines and translucent error strips join only successive finite-element endpoints.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from string import ascii_lowercase

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
import numpy as np
import pandas as pd

CASES = ("layout_0496_lc3", "layout_0902_lc6", "layout_0306_lc7", "layout_0918_lc5")
COLUMNS = (("FEM", None), ("forward", "A1"), ("forward", "A7"),
           ("inverse", "A1"), ("inverse", "A7"))
WIDTH, HEIGHT = 684., 418.
COLUMN_EDGES = np.linspace(5.0, WIDTH - 5, 6)
COLUMN_WIDTH = np.diff(COLUMN_EDGES)[0]
INK, SECONDARY, LINE = "#233039", "#53616a", "#bbc5c8"
WORKING, IMPACT = "#735269", "#a14b29"
TRUE_FORCE, INFERRED = "#282e32", "#783e6d"
FEM, CONTEXT = "#49525a", "#a2a6a7"
MOTION_FACTOR = 20.
ERROR_MAP = mpl.colors.LinearSegmentedColormap.from_list("motion", [
    "#436070", "#768f8a", "#afad87", "#ccab72", "#a05526"])
ERROR_NORM = mpl.colors.PowerNorm(gamma=.5, vmin=0., vmax=100., clip=True)
METADATA = {"CreationDate": None, "ModDate": None}


def style():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold", "text.color": INK, "pdf.fonttype": 42,
        "svg.fonttype": "none", "svg.hashsalt": "four-original-scaffold-examples",
        "path.simplify": False, "axes.unicode_minus": True,
    })


def put(fig, x, y, text, size=8.7, **kwargs):
    return fig.text(x / WIDTH, y / HEIGHT, text, fontsize=size,
                    ha=kwargs.pop("ha", "left"), va=kwargs.pop("va", "center"), **kwargs)


def box(fig, x, y, width, height):
    return fig.add_axes((x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT))


def rule(fig, x0, x1, y, color=LINE, width=.5, **kwargs):
    fig.add_artist(Line2D([x0 / WIDTH, x1 / WIDTH], [y / HEIGHT, y / HEIGHT],
                          transform=fig.transFigure, color=color, lw=width, **kwargs))


def points_axes(fig, x, y, w, h):
    ax = box(fig, x, y, w, h)
    ax.set(xlim=(0, w), ylim=(0, h), aspect="equal")
    ax.set_axis_off()
    return ax


def load_fields(folder, cases):
    fields = []
    for name in cases:
        with np.load(folder / f"fields_{name}.npz", allow_pickle=False) as archive:
            f = dict(archive)
        live = f["true_live_z_kN"]
        free = f["free_z"].astype(bool)
        assert np.allclose(live, f["working_z_kN"] + f["impact_z_kN"], atol=1.e-8)
        assert np.allclose(live[~free], 0, atol=1.e-8)
        for model in ("A1", "A7"):
            fv = f["inverse_live_z_kN_"+model]
            assert np.isfinite(fv[free]).all()
            assert np.allclose(fv[free], (f["inverse_force_"+model][:,1] - f["gravity_z_kN"])[free])
        fields.append(f)
    return fields


def point_arrows(ax, tips, signed, scale, colour, *, width=1.35, dx=0., zorder=6,
                 edgeonly=False, identity=None):
    """Physical sign is up-positive. Both polygon endpoints maintain exact length."""
    signed = np.asarray(signed, float)
    keep = np.isfinite(signed) & (signed != 0)
    tips = np.asarray(tips)[keep]
    magnitudes = np.abs(signed[keep]) * scale
    direction = np.sign(signed[keep])
    if not len(tips):
        return
    head = np.minimum(magnitudes * .44, 3.85)
    half = np.minimum(head * .54, width)
    shaft = half * .35
    off_x = np.stack([0*half, half, shaft, shaft, -shaft, -shaft, -half], axis=1)
    off_y = np.stack([0*head, head, head, magnitudes, magnitudes, head, head], axis=1)
    xy = np.stack([tips[:,0,None] + dx + off_x,
                   tips[:,1,None] - direction[:,None]*off_y], axis=-1)
    pc = PolyCollection(xy, facecolor="none" if edgeonly else colour,
                        edgecolor=colour if edgeonly else "none",
                          lw=np.minimum(.46,magnitudes*.17) if edgeonly else 0,
                          zorder=zorder, clip_on=True)
    pc.set_gid(identity)
    ax.add_collection(pc)


def force_scale(fields):
    maximum = 0.
    for f in fields:
        free = f["free_z"].astype(bool)
        for key in ("working_z_kN","impact_z_kN","true_live_z_kN","inverse_live_z_kN_A1","inverse_live_z_kN_A7"):
            maximum = max(maximum, np.max(np.abs(f[key][free])))
    # A common print length for 1 kN on every case and in both plates.
    return min(12., 29. / maximum)


def case_projection(f, cw, gh, arrow_scale):
    moves = [f["fem_motion"]] + [f[f"{task}_motion_{model}"] for task,model in COLUMNS[1:]]
    xyz=f["xyz"]
    azimuth, elevation = np.deg2rad([25., 15.])
    right = np.array([np.cos(azimuth), -np.sin(azimuth), 0.])
    up = np.array([np.sin(azimuth)*np.sin(elevation),
                   np.cos(azimuth)*np.sin(elevation), np.cos(elevation)])
    camera = np.column_stack((right, up))
    shapes = []
    for movement in moves:
        deformed = xyz.copy()
        deformed[:, [0, 2]] += MOTION_FACTOR * movement[:, :2]
        shapes.append(deformed @ camera)
    cloud = np.concatenate(shapes)
    lo, hi = np.min(cloud, axis=0), np.max(cloud, axis=0)
    ref = shapes[0]
    # Fit all curve endpoints and arrow tails on each case's common set of axes.
    def bounds(scale):
        pts = [cloud*scale]
        for key in ("working_z_kN","impact_z_kN","true_live_z_kN","inverse_live_z_kN_A1","inverse_live_z_kN_A7"):
            force=f[key]
            keep=np.isfinite(force) & (force != 0)
            tails = ref[keep]*scale
            tails[:,1] -= arrow_scale*force[keep]
            pts.append(tails)
        all_pts=np.vstack(pts)
        return all_pts.min(axis=0),all_pts.max(axis=0)
    left,right=0., min((cw-8)/(hi[0]-lo[0]),(gh-6)/(hi[1]-lo[1]))*1.01
    for _ in range(32):
        trial=.5*(left+right)
        a,b=bounds(trial)
        if np.all(b-a <= [cw-8, gh-6]):
            left=trial
        else:
            right=trial
    a,b=bounds(left)
    shift=.5*(np.array([cw,gh])-a-b)
    return [p*left+shift for p in shapes]


def lines(ax, paths, **style):
    artist=LineCollection(paths,**style)
    ax.add_collection(artist)
    return artist


def member_chains(f):
    """Join consecutive elements when dashing the FEM pole centreline."""
    edges=f["beam_ends"]
    chains=[]
    for name in np.unique(f["member_type"]):
        selected=np.flatnonzero(f["member_type"]==name)
        graph=defaultdict(list)
        for k in selected:
            i,j=edges[k]
            graph[i].append((j,k))
            graph[j].append((i,k))
        remaining=set(selected)
        def follow(v,w,k):
            path=[v,w]
            remaining.remove(k)
            while len(graph[w])==2:
                nxt=next(((end,edge) for end,edge in graph[w] if edge in remaining),None)
                if nxt is None:
                    break
                w,k=nxt
                path.append(w)
                remaining.remove(k)
            return np.asarray(path)
        for v,neighbours in graph.items():
            if len(neighbours)==2:
                continue
            for w,k in neighbours:
                if k in remaining:
                    chains.append(follow(v,w,k))
        while remaining:
            k=min(remaining)
            v,w=edges[k]
            chains.append(follow(v,w,k))
    assert sum(len(ch)-1 for ch in chains)==len(edges)
    return chains


def spatial_errors(pred,reference,mask):
    ref_rms=np.array([np.sqrt(np.mean(reference[mask[:,j],j]**2)) for j in range(3)])
    squared=np.where(mask,((pred-reference)/ref_rms)**2,0.)
    count=mask.sum(axis=1)
    score=np.full(len(pred),np.nan)
    np.divide(squared.sum(axis=1),count,out=score,where=count>0)
    return 100.*np.sqrt(score)


def motion_strokes(ax,pose,ref,edges,score,width,layer,gid):
    if len(edges)==0:
        return
    values=score[edges]
    steps=np.clip(np.ceil(18*np.abs(np.diff(ERROR_NORM(values),axis=1)[:,0])),1,12).astype(int)
    for n in np.unique(steps):
        keep=steps==n
        a,b=edges[keep].T
        t=np.linspace(0.,1.,n+1)[None,:,None]
        pred=pose[a,None,:]*(1-t)+pose[b,None,:]*t
        true=ref[a,None,:]*(1-t)+ref[b,None,:]*t
        strips=np.stack((true[:,:-1],true[:,1:],pred[:,1:],pred[:,:-1]),axis=2).reshape(-1,4,2)
        seg=np.stack((pred[:,:-1],pred[:,1:]),axis=2).reshape(-1,2,2)
        mid=(np.arange(n)+.5)/n
        value=values[keep,:1]*(1-mid)+values[keep,1:] *mid
        colors=ERROR_MAP(ERROR_NORM(value.ravel()))
        # A strip occupies precisely the gap between matching FEM and model elements.
        ax.add_collection(PolyCollection(strips,facecolors=colors,edgecolors="none",
                                          alpha=.42,zorder=layer-.25,gid=f"{gid}_gap_{n}"))
        lines(ax,seg,colors=colors,linewidths=width,capstyle="butt",zorder=layer).set_gid(f"{gid}_motion_{n}")


def structures(fig, f, y, arrow_scale, case):
    h=88.5
    w=COLUMN_WIDTH-3.
    shapes=case_projection(f,w,h,arrow_scale)
    ref=shapes[0]
    beams=f["beam_ends"]
    free=f["free_z"].astype(bool)
    side=f["xyz"][:,1]
    back=(side[beams]==side.max()).all(axis=1)
    front=(side[beams]==side.min()).all(axis=1)
    chains=member_chains(f)
    for j,(task,model) in enumerate(COLUMNS):
        ax=points_axes(fig,COLUMN_EDGES[j]+1.5,y,w,h)
        pose=shapes[j]
        if j==0:
            lines(ax,pose[beams[back]],colors="#808b91",linewidths=.47,zorder=2).set_gid(case+"_rear")
            lines(ax,pose[beams[~(back|front)]],colors=CONTEXT,linewidths=.35,zorder=1).set_gid(case+"_cross")
            lines(ax,pose[beams[front]],colors="#414c54",linewidths=.67,zorder=3).set_gid(case+"_front")
            lines(ax,pose[f["link_ends"]],colors=CONTEXT,linewidths=.29,zorder=1)
            ground=np.isclose(f["xyz"][:,2],0.) & f["restraints"][:,:3].all(axis=1)
            pin=pose[ground,None,:]+np.array([[0.,0.],[-1.3,-2.1],[1.3,-2.1]])
            supports=PolyCollection(pin,closed=True,facecolors="white",edgecolors=FEM,
                                    linewidths=.43,zorder=4)
            supports.set_gid(case+"_ground_pins")
            ax.add_collection(supports)
            # Coincident categories separate by 1.6 pt solely along the paper x axis.
            both=(f["working_z_kN"]!=0)&(f["impact_z_kN"]!=0)
            for name,color,side in (("working",WORKING,-1.),("impact",IMPACT,1.)):
                tips=ref.copy()
                tips[both,0]+=.85*side
                point_arrows(ax,tips,f[name+"_z_kN"],arrow_scale,color,width=1.75,identity=f"{case}_{name}")
            idx=np.argmax(np.abs(f["true_live_z_kN"]))
            ax.scatter(*ref[idx],s=18,facecolors="none",edgecolors=TRUE_FORCE,linewidths=.65,zorder=7)
            label_pos={"layout_0496_lc3":(3,h*.45),"layout_0902_lc6":(w-3,h*.22),
                       "layout_0306_lc7":(3,h-3),"layout_0918_lc5":(w-3,h-3)}[case]
            ax.annotate(f["joint_ids"][idx],xy=ref[idx],xytext=label_pos,
                        ha="left" if label_pos[0]<w/2 else "right",va="center",
                        fontsize=8.3,color=TRUE_FORCE,zorder=8,
                        bbox=dict(boxstyle="square,pad=.07",facecolor="white",edgecolor="none"),
                        arrowprops=dict(arrowstyle="-",lw=.59,color=TRUE_FORCE,shrinkB=2.5))
        else:
            field=f[task+"_motion_"+model]
            scores=spatial_errors(field,f["fem_motion"],f["forward_mask"])
            eligible=np.isfinite(scores[beams]).all(axis=1)
            lines(ax,pose[f["link_ends"]],colors=CONTEXT,linewidths=.26,zorder=1)
            lines(ax,pose[beams[~eligible]],colors=CONTEXT,linewidths=.34,zorder=1)
            gid=f"{case}_{task}_{model}"
            motion_strokes(ax,pose,ref,beams[eligible&back],scores,.55,2,gid+"_back")
            motion_strokes(ax,pose,ref,beams[eligible&~back],scores,.87,3,gid+"_other")
            lines(ax,[ref[ch] for ch in chains],colors=FEM,linewidths=.26,
                  linestyles=(0,(1.15,1.95)),alpha=.85,zorder=4)
            if task=="inverse":
                # Use the same FEM joint position for both forces. Reference and
                # estimate sit 1.8 pt apart with a shared head elevation.
                point_arrows(ax,ref[free],f["true_live_z_kN"][free],arrow_scale,TRUE_FORCE,
                             width=1.55,dx=-.90,zorder=5,edgeonly=True,identity=f"{case}_{model}_true_live")
                point_arrows(ax,ref[free],f["inverse_live_z_kN_"+model][free],arrow_scale,INFERRED,
                             width=1.55,dx=.90,zorder=6,identity=f"{case}_{model}_inferred_live")


def eq_text(value):
    m,exp=format(float(value),".2e").split("e")
    return r"$"+m+r"\times 10^{"+str(int(exp))+r"}$"


def descriptor(fig,f,case,order,y):
    layout=case.split("_")[1]
    put(fig,8,y,f"({ascii_lowercase[order]})  Layout {layout}",12.7,weight="bold",family="DejaVu Serif")



MODEL_COLOR = {"A1": "#606568", "A7": "#255f91"}
MEASURE = TextToPath()


def winning(scores, model):
    """Compare unrounded paired errors, giving both models credit for a tie."""
    other = "A7" if model == "A1" else "A1"
    a, b = np.asarray(scores[model]), np.asarray(scores[other])
    return (a < b) | np.isclose(a, b, rtol=1.e-12, atol=1.e-15)


def value_label(fig, x, y, text, size, model, best, **kwargs):
    if best:
        tint = tuple(.8 + .2*c for c in mpl.colors.to_rgb(MODEL_COLOR[model]))
        kwargs.update(weight="bold", color="black",
                      bbox=dict(boxstyle="square,pad=.08", facecolor=tint, edgecolor="none"))
        if text.startswith("$"):
            text = r"$\mathbf{" + text[1:-1] + "}$"
    return put(fig, x, y, text, size, **kwargs)


def three_values(fig, center, y, scores, model, precisions):
    # Keep the same three positions even when different models win each component.
    font = FontProperties(size=10.5)
    tokens = [format(float(v), f".{p}f") for v, p in zip(scores[model], precisions)]
    widths = [MEASURE.get_text_width_height_descent(t, font, ismath=False)[0] for t in tokens]
    gap = MEASURE.get_text_width_height_descent("    ", font, ismath=False)[0]
    x = center - (sum(widths) + 2*gap)/2
    for word, width, best in zip(tokens, widths, winning(scores, model)):
        value_label(fig, x, y, word, 10.5, model, best)
        x += width + gap


def score_rows(fig, f, y):
    labx = COLUMN_EDGES[0]+5
    labels = [r"NRMSE (%)   $U_x$ / $U_z$ / $R_y$", r"NRMSE (%)   $EI$ / $K_{Uz}$ / $S_z$", "Equilibrium  (EQ)"]
    for k, label in enumerate(labels):
        put(fig, labx, y-12.3*k, label, 10.2)
    target = np.argmax(np.abs(f["true_live_z_kN"]))
    reference = f["true_live_z_kN"][target]
    put(fig, labx, y-36.9, f"{f['joint_ids'][target]} downward (kN)", 10.2)
    put(fig, COLUMN_EDGES[1]-7, y-36.9, f"{-reference:.2f}", 10.3, ha="right")
    for j, (task, model) in enumerate(COLUMNS[1:], 1):
        center = .5*(COLUMN_EDGES[j]+COLUMN_EDGES[j+1])
        motion = {m: f[f"{task}_{m}_motion_nrmse"] for m in MODEL_COLOR}
        equilibrium = {m: float(f[f"{task}_{m}_eq"]) for m in MODEL_COLOR}
        three_values(fig, center, y, motion, model, (3, 3, 3))
        value_label(fig, center, y-24.6, eq_text(equilibrium[model]), 10.2, model,
                    winning(equilibrium, model), ha="center")
        if task == "inverse":
            properties = {m: f[f"inverse_{m}_target_nrmse"] for m in MODEL_COLOR}
            three_values(fig, center, y-12.3, properties, model, (2, 2, 3))
            force = {m: float(f[f"inverse_live_z_kN_{m}"][target]) for m in MODEL_COLOR}
            error = {m: abs(value-reference) for m, value in force.items()}
            value_label(fig, center, y-36.9, f"{-force[model]:.2f}", 10.5, model,
                        winning(error, model), ha="center")


def legends(fig,scale):
    y=368.
    fig.add_artist(Line2D([150/WIDTH],[y/HEIGHT],marker="o",ls="none",mec=FEM,
                          mfc="none",mew=.6,ms=4.2,transform=fig.transFigure))
    put(fig,158,y,"Peak load",10.)
    for x,col,label,outline in [(205,WORKING,"Working",False),(269,IMPACT,"Impact",False),
                                (521,TRUE_FORCE,"Applied total",True),(598,INFERRED,"Predicted total",False)]:
        ax=points_axes(fig,x,y-7.,14,14.)
        point_arrows(ax,np.array([[7.,7.-scale/2]]),[-1.],scale,col,width=1.7,edgeonly=outline)
        put(fig,x+15,y,label,10.1)
    ruler_x=407.
    rule(fig,ruler_x,ruler_x+scale,y,color=INK,width=.7)
    for xi in [ruler_x,ruler_x+scale]:
        fig.add_artist(Line2D([xi/WIDTH,xi/WIDTH],[(y-2.2)/HEIGHT,(y+2.2)/HEIGHT],lw=.6,color=INK,
                              transform=fig.transFigure))
    put(fig,ruler_x+scale+5,y,"1 kN arrow length",10.)
    y=29.
    put(fig,74,y,r"Combined $U_x$, $U_z$, $R_y$ error (%)",10.1)
    ax=box(fig,227,y+1.8,176,4.8)
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=ERROR_NORM,cmap=ERROR_MAP),cax=ax,orientation="horizontal",
                    ticks=[0,5,10,25,50,100])
    cb.set_ticklabels(["0","5","10","25","50","≥100"])
    cb.ax.tick_params(length=1.5,width=.4,pad=.4,labelsize=8.9)
    cb.outline.set_linewidth(.4)
    put(fig,565,y,f"In-plane translations ×{MOTION_FACTOR:g}",10.)
    rule(fig,447,467,y,color=FEM,width=.8,linestyle=(0,(1.4,2.4)))
    put(fig,473,y,"FEM centreline",10.)


def divider(fig,left,right,y):
    rule(fig,left,right,y,color="#444c53",width=.50,linestyle=(0,(4,3)))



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


def draw(fields,cases,folder):
    arrow_scale=force_scale(fields)
    for plate in range(2):
        fig=plt.figure(figsize=(WIDTH/72,HEIGHT/72),facecolor="white")
        for x0,x1,label in [(0,1,"FEM reference"),(1,3,"Forward prediction"),(3,5,"Inverse reconstruction")]:
            a,b=COLUMN_EDGES[x0],COLUMN_EDGES[x1]
            put(fig,(a+b)*.5,409.,label,13.1,ha="center",weight="bold",family="DejaVu Serif")
            divider(fig,a+4,b-4,400.1)
        for j,title in enumerate(("Response and loads","GNN","HHH+Phy","GNN","HHH+Phy")):
            put(fig,(COLUMN_EDGES[j]+COLUMN_EDGES[j+1])*.5,391,title,11.1,ha="center",
                weight="bold",family="DejaVu Serif")
        legends(fig,arrow_scale)
        projected_axes(fig, 28, 397, -10.66, -5.92, 19, 9.3)
        divider(fig,7,WIDTH-7,6.)
        for j in range(2):
            order=plate*2+j
            case=cases[order]
            f=fields[order]
            top=368.-163.*j
            descriptor(fig,f,case,order,top)
            structures(fig,f,top-96.,arrow_scale,case)
            score_rows(fig,f,top-103.)
            if j==0:
                divider(fig,7,WIDTH-7,top-149.)
        for ext in ('pdf','svg'):
            metadata=METADATA if ext=='pdf' else {"Date":None}
            fig.savefig(folder/f"Figure_16_heldout_comparison_{ascii_lowercase[plate]}.{ext}",metadata=metadata)
        plt.close(fig)
    print(f"Arrow scale {arrow_scale:.8f} pt/kN.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fields",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--helpers",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--selection",type=Path,help="Optional CSV with the four ordered case IDs in column case")
    args=parser.parse_args()
    cases=CASES if args.selection is None else tuple(pd.read_csv(args.selection).case)
    assert len(cases)==4 and len({case.rsplit('_',1)[0] for case in cases})==4
    args.output.mkdir(parents=True,exist_ok=True)
    style()
    draw(load_fields(args.fields,cases),cases,args.output)

