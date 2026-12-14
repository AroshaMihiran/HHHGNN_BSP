"""Plot direct inverse estimates of signed reactions at the restrained coordinates.

Run in the manuscript edition with the saved held-out fields and Matplotlib.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as VectorPath
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D
from matplotlib.ticker import MaxNLocator

HOME = Path(__file__).resolve().parent
FIG = HOME / "detailed_figures"
DATA = HOME / "data"
MODELS = ("A1", "A7")
GROUPS = (("base", 2, 1, 1.0, "Base $R_z$ (kN)"),
          ("putlog", 0, 0, 1000., "Putlog $R_x$ (N)"))
plates = (("0496","0902"),("0306","0918"))
plt.rcParams.update({"font.family":"serif", "font.serif":["Times New Roman","DejaVu Serif"],
                     "mathtext.fontset":"custom","mathtext.rm":"Times New Roman","mathtext.it":"Times New Roman:italic","font.size":10, "pdf.fonttype":42, "svg.fonttype":"none"})
rows = []
checks = []
statistics = []
# Net-force ranges on the original inverse test split, in kN (Table B.1).
# A standalone copy of the study uses the same archived limits.
ranges = {"base":25.8991641998291-(-8.706233024597168),
          "putlog":0.5219343304634094-(-0.5217583775520325)}
limits = HOME.parent.parent / "models" / "test_ranges.csv"
if limits.is_file():
    with limits.open(encoding="utf-8-sig",newline="") as stream:
        records={r["target"]:float(r["FEM_max"])-float(r["FEM_min"])
                 for r in csv.DictReader(stream) if r["task"]=="inverse"}
    for group,target in (("base","Sz"),("putlog","Sx")):
        np.testing.assert_allclose(ranges[group],records[target],rtol=1e-12)

def joint_labels(fig, ax, ids, height, scores):
    """Number the supports in plotted order. The symbols match the legend."""
    left = ax.get_position().x0
    right = ax.get_position().x1
    centre = .5*(left+right)
    xmin,xmax=ax.get_xlim()
    for at,joint in enumerate(ids,1):
        x = left+(right-left)*(at-xmin)/(xmax-xmin)
        fig.add_artist(Line2D([x,x],[1-69/height,1-71/height],color="#747979",
                              lw=.45,transform=fig.transFigure))
        fig.text(x,1-73/height,str(joint).removeprefix("J"),ha="center",va="top",
                 rotation=90,fontsize=7.9,color="#233039")
    y=1-103/height
    fig.text(centre-60/734.4,y,"NRMSE",fontsize=9.5,color="#233039")
    for i,(offset,marker,colour) in enumerate(((-19,"o","#555b5e"),(25,"+","#255f91"))):
        x=centre+offset/734.4
        fig.add_artist(Line2D([x],[y+3/height],marker=marker,ls="none",mec=colour,mfc="none",
                              mew=.85,ms=4.1 if i==0 else 5,transform=fig.transFigure))
        fig.text(x+5.5/734.4,y,f"{scores[i]:.3f}%",fontsize=9.5,color=colour,
                 weight="bold" if scores[i]==min(scores) else "normal")

def ordinate(fig, ax, height, bottom_tip, top_tip):
    """Extend the signed reaction axis past the ticks using the artwork's arrow profile."""
    x = ax.get_position().x0 * 734.4
    if x>590 and bottom_tip<14:
        # Preserve the additional clearance around the half-newton tick.
        x+=.32288
        bottom_tip+=.92434
        top_tip+=.92434
    colour = "#747979"
    ax.spines["left"].set_visible(False)
    fig.add_artist(Line2D([x/734.4]*2, [(bottom_tip+4.828)/height,(top_tip-4.828)/height],
                          lw=.8, color=colour, transform=fig.transFigure))
    profile = VectorPath([(0,0), (.843,2.272), (2.281,5.091), (3.805,6.838),
                          (0,5.462), (-3.805,6.838), (-2.281,5.091), (-.842,2.272), (0,0)],
                         [1,4,4,4,2,2,4,4,4])
    for tip, direction in ((bottom_tip,1), (top_tip,-1)):
        shape = Affine2D().scale(1,direction).translate(x,tip).scale(1/734.4,1/height)
        fig.add_artist(PathPatch(profile, transform=shape+fig.transFigure, facecolor=colour,
                                 edgecolor="none"))


for letter, cases in zip("ab", plates):
    height = 107.5
    plot_top, lower, upper = ((28.2102,13.3175,79.0253) if letter == "a" else
                              (28.4797,16.2315,83.7460))
    fig, axes = plt.subplots(1,4,figsize=(10.2,height/72))
    fig.subplots_adjust(left=.042,right=.996,bottom=1-(plot_top+38.1024)/height,
                        top=1-plot_top/height,wspace=.33)
    lower+=height-97.3333
    upper+=height-97.3333
    baseline = 1 - 9/height
    y = baseline + 2.7/height
    fig.add_artist(Line2D([274/734.4,292/734.4],[y,y],color="#20272a",lw=.95,transform=fig.transFigure))
    fig.text(297/734.4,baseline,"FEM",fontsize=10.5,color="#233039")
    for x,tx,model,marker,colour in ((349,357,"GNN","o","#606568"),(409,418,"HHH+Phy","+","#255f91")):
        fig.add_artist(Line2D([x/734.4],[y],marker=marker,ls="none",mec=colour,mfc="none",
                              mew=.9,ms=4.2 if marker=="o" else 5.2,transform=fig.transFigure))
        fig.text(tx/734.4,baseline,model,fontsize=10.5,color="#233039")
    for j,case in enumerate(cases):
        f, = DATA.glob(f"fields_layout_{case}_*.npz")
        with np.load(f) as a:
            restraint = a["restraints"].astype(bool)
            base = np.isin(a["joint_type"], ["standard-base","bracing-base-offset"])
            np.testing.assert_array_equal(base, restraint[:,2])
            putlog = restraint[:,0] & ~base
            assert putlog.any() and np.all(a["xyz"][putlog,2]>0)
            for k,(support,c,pc,scale,label) in enumerate(GROUPS):
                use = base if k==0 else putlog
                assert a["force_mask"][use,pc].all()
                p = a["fem_applied"][use,c]
                ref = a["fem_reaction"][use,c]
                np.testing.assert_allclose(a["fem_force"][use,pc]-p,ref,atol=2e-9)
                if c==0: assert np.all(p==0)
                else: np.testing.assert_allclose(p,a["gravity_z_kN"][use],atol=1e-9)
                preds=[a["inverse_force_"+m][use,pc]-p for m in MODELS]
                assert all(np.isfinite(np.r_[ref,*preds]))
                for joint,truth,g,h,load in zip(a["joint_ids"][use],ref,*preds,p):
                    rows.append((case,support,["Rx","Ry","Rz"][c],joint,load,truth,g,h))
                # One position per restraint, sorted by longitudinal coordinate.
                xyz=a["xyz"][use]
                if support=="base":
                    # At each standard pair the front (Y=0) precedes the back.
                    standard=a["joint_type"][use]=="standard-base"
                    pairs=np.lexsort((xyz[:,1],xyz[:,0]))
                    feet=pairs[~standard[pairs]]
                    assert len(feet)==2 and xyz[feet[0],0]==min(xyz[:,0]) and xyz[feet[1],0]==max(xyz[:,0])
                    order=np.r_[feet[:1],pairs[standard[pairs]],feet[1:]]
                else:
                    # At the same X coordinate the lower putlog comes first.
                    order=np.lexsort((xyz[:,2],xyz[:,0]))
                assert np.all(np.diff(xyz[order,0])>=0)
                rank=np.arange(1,len(ref)+1)
                ax=axes[2*j+k]
                ax.spines[["top","right","bottom"]].set_visible(False)
                ordinate(fig, ax, height, lower, upper)
                ax.tick_params(axis="y",length=2,width=.5,pad=2,labelsize=9.4)
                ax.set_xticks([])
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3,steps=[1,2,5,10]))
                ax.axhline(0,color="#c6c9c8",lw=.5)
                ax.plot(rank,ref[order]*scale,"-",lw=.95,color="#20272a",zorder=2)
                ax.plot(rank,preds[0][order]*scale,"o",ms=2.8,mfc="none",mew=.65,mec="#606568",label="GNN")
                ax.plot(rank,preds[1][order]*scale,"+",ms=3.6,mew=.75,color="#255f91",label="HHH+Phy")
                ax.set_title(case+"  "+label,fontsize=10.4,pad=6,fontfamily="DejaVu Serif",weight="semibold")
                if case=="0902" and k==1:
                    # Complete the half-newton tick interval below zero without changing the plot scale.
                    ax.set_ylim(ax.get_ylim())
                    offset = ax.get_yaxis_transform()
                    ax.add_line(Line2D([0,-2/140.404],[-.5,-.5],transform=offset,
                                       color="black",lw=.5,clip_on=False))
                    ax.annotate("−0.5",(0,-.5),xycoords=offset,xytext=(-4,0),
                                textcoords="offset points",annotation_clip=False,ha="right",
                                va="center_baseline",fontsize=9.4)
                rmses=[float(np.sqrt(np.mean((v-ref)**2))) for v in preds]
                checks.append((case,support,len(ref),*rmses))
                scores=[100*error/ranges[support] for error in rmses]
                joint_labels(fig,ax,a["joint_ids"][use][order],height,scores)
                for i,model in enumerate(("GNN","HHH+Phy")):
                    idx=np.argmax(abs(preds[i]-ref))
                    statistics.append([case,support,model,len(ref),ranges[support],rmses[i],scores[i],
                                       a["joint_ids"][use][idx],ref[idx],
                                       abs(preds[i][idx]-ref[idx]),abs(preds[1-i][idx]-ref[idx])])
    for ext in ["pdf","svg"]:
        d = FIG if ext=="pdf" else HOME/"artwork"
        fig.savefig(d/f"Figure_16_heldout_reactions_{letter}.{ext}")
    plt.close(fig)
with (DATA/"heldout_reactions.csv").open("w",newline="",encoding="utf8") as f:
    w=csv.writer(f);w.writerow(["layout","restraint","component","joint","applied_kN","FEM_kN","GNN_kN","HHH_Phy_kN"]); w.writerows(rows)
with (DATA/"heldout_reaction_rmse.csv").open("w",newline="",encoding="utf8") as f:
    w=csv.writer(f);w.writerow(["layout","restraint","n","GNN_RMSE_kN","HHH_Phy_RMSE_kN"]); w.writerows(checks)
assert len(rows)==125 and len(checks)==8
with (DATA/"heldout_reaction_errors.csv").open("w",newline="",encoding="utf8") as f:
    w=csv.writer(f)
    w.writerow(["layout","restraint","model","n","test_range_kN","RMSE_kN","NRMSE_pct",
                "max_error_joint","FEM_here_kN","max_abs_error_kN","other_abs_error_here_kN"])
    w.writerows(statistics)
