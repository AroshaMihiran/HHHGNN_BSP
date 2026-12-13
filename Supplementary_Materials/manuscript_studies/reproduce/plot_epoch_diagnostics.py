"""Draw the learning curves and constraint diagnostics from the bundled tables.

python plot_epoch_diagnostics.py DATA_DIR OUTPUT_DIR
Add --guide to draw the supplementary six-panel plate.
"""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

MODELS=["GNN","H","HH","HHH","HHH+Phy"]
NAMES=["Local graph","Element\u2013link","Span hierarchy","Member hierarchy","Member + physics"]
IDS=["A1","A3","A4","A5","A7"]
TRAIN="#38647c"
VAL="#ad5436"
SHADE="#e8e5dd"
INK="#22282a"
COLORS=["#606568", "#cd741d", "#37834d", "#7254a3", "#255f91"]
DASHES=["solid",(0,(5.5,2.2)),(0,(3.0,1.25)),(0,(6.0,1.4,1.5,1.4)),"solid"]
FONT=findfont("Times New Roman",fallback_to_default=False) if any(
    f.name=="Times New Roman" for f in mpl.font_manager.fontManager.ttflist) else None
mpl.rcParams.update({"font.family":"serif","font.serif":["Times New Roman" if FONT else "STIXGeneral","DejaVu Serif"],
                     "font.size":9,"svg.fonttype":"none","svg.hashsalt":"bamboo-constraint-history",
                     "pdf.fonttype":42,"axes.linewidth":.65,"axes.labelcolor":INK,
                     "axes.edgecolor":"#55595b","axes.spines.right":False,"axes.spines.top":False,
                     "xtick.color":INK,"ytick.color":INK,"text.color":INK})


def title(ax,label):
    ax.set_title(label,family="DejaVu Serif",fontsize=10.2,fontweight="bold",loc="left",pad=4)


def ticks(ax,values,labels=None):
    ax.set_yticks(values,labels=labels or [format(y,"g") for y in values])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.minorticks_off()
    ax.grid(axis="y",color="#d7d7d5",linewidth=.4)
    ax.tick_params(length=2.6,width=.55,pad=2.3,labelsize=8.8)
    ax.set_axisbelow(True)


def configure(ax,task):
    end=1000 if task=="forward" else 500
    ax.set_xlim(-end*.014,end*1.015)
    ax.set_xticks([0,end//2,end])
    ax.set_yscale("log")


def ramp(ax,task):
    start,end=(230,329) if task=="forward" else (62,161)
    ax.axvspan(start,end,facecolor=SHADE,zorder=0)


def curves(ax,d,metric):
    for field,color,style in [("training",TRAIN,"solid"),("validation",VAL,(0,(3.1,1.5)))]:
        y=d[field+"_"+metric]
        if y.notna().any():
            ax.plot(d.epoch,y,color=color,ls=style,lw=.82,zorder=2 if field=="training" else 3)


def checkpoint_marker(ax,d,metric):
    selected=d[d.is_selected==1]
    assert len(selected)==1
    ax.plot(selected.epoch,selected["validation_"+metric],"o",ms=4.5,mew=.85,
            mfc="white",mec=INK,zorder=5,clip_on=False)


def key(fig,y=.963):
    items=[Line2D([],[],color=TRAIN,lw=1),Line2D([],[],color=VAL,lw=1,ls=(0,(3.1,1.5))),
           Line2D([],[],marker="o",mfc="white",mec=INK,mew=.8,ls="none",ms=4.8),
           mpl.patches.Patch(facecolor=SHADE,edgecolor="none")]
    fig.legend(items,["Training","Validation","Selected checkpoint","Penalty ramp"],loc="upper center",
               bbox_to_anchor=(.53,y),ncol=4,fontsize=9.2,frameon=False,columnspacing=1.45,
               handletextpad=.4,handlelength=1.5,borderaxespad=0)


def save(fig,out,stem):
    for suffix in ("pdf","svg"):fig.savefig(out/(stem+"."+suffix),metadata={"Creator":"Bamboo scaffold study"})
    plt.close(fig)


def supervised_panels(d,task,out):
    fig,axes=plt.subplots(1,5,figsize=(7.08,2.12),sharey=True)
    fig.subplots_adjust(left=.093,right=.981,top=.735,bottom=.295,wspace=.23)
    for i,(ax,name,label) in enumerate(zip(axes,NAMES,MODELS)):
        values=d[d.task.eq(task)&d.model.eq(name)]
        configure(ax,task)
        if i==4:ramp(ax,task)
        curves(ax,values,"mse")
        checkpoint_marker(ax,values,"mse")
        title(ax,chr(97+i)+") "+label)
        bounds=(.012,1.13) if task=="forward" else (.08,1.12)
        levels=[.02,.1,.5,1] if task=="forward" else [.1,.2,.5,1]
        ax.set_ylim(*bounds);ticks(ax,levels)
    axes[0].set_ylabel("Supervised MSE")
    fig.text(.538,.085,"Epoch",ha="center",fontsize=10)
    key(fig)
    save(fig,out,task+"_training_curves")


def selected_scores(data):
    raw=pd.read_csv(data/"forward_validation_checkpoint_eq.csv.gz")
    scores=[]
    for mid in IDS:
        q=raw.loc[raw.model==mid].sort_values("layout").reset_index(drop=True)
        assert len(q)==q.layout.nunique()==1444
        groups=q.groupby(q.index//256).sum(numeric_only=True)
        assert len(groups)==6
        score=sum((groups["sse_"+c]/groups["n_"+c]).mean() for c in ("Fx","Fz","My"))
        scores.append(score)
    return np.array(scores)


def equilibrium_trace(ax,d,task):
    configure(ax,task);ramp(ax,task)
    curves(ax,d,"eq");checkpoint_marker(ax,d,"eq")
    if task=="forward":
        ax.set_ylim(.00013,.003);ticks(ax,[.0002,.0005,.001,.002])
    else:
        ax.set_ylim(.008,.30);ticks(ax,[.01,.03,.1,.3])
    ax.set_xlabel("Epoch");ax.set_ylabel("Equilibrium score")


def checkpoints(ax,values,task):
    ax.set_yscale("log")
    for i, (value, ink) in enumerate(zip(values, COLORS)):
        ax.plot(i, value, linestyle="none", marker="o", ms=5.3, color=ink)
    if task=="forward":
        ax.set_ylim(.00013,.016);ticks(ax,[.0002,.001,.01])
    else:
        ax.set_ylim(.008,.04);ticks(ax,[.01,.02,.03,.04])
    ax.set_xlim(-.5,4.55);ax.set_xticks(np.arange(5),labels=MODELS)
    ax.set_ylabel("Validation equilibrium score")


def equilibrium_plate(d,scores,task,out):
    fig,(left,right)=plt.subplots(1,2,figsize=(7.08,2.28))
    fig.subplots_adjust(left=.11,right=.982,top=.735,bottom=.225,wspace=.39)
    equilibrium_trace(left,d,task);title(left,"a) HHH+Phy during training")
    checkpoints(right,scores,task);title(right,"b) Selected checkpoints")
    key(fig,.98)
    save(fig,out,task+"_equilibrium_curves")


def guide_plate(d,scores,boundary,out):
    fig,axes=plt.subplots(3,2,figsize=(7.08,7.25))
    fig.subplots_adjust(left=.118,right=.971,top=.9,bottom=.076,wspace=.38,hspace=.78)
    key(fig,.987)
    f=d[d.model.eq(NAMES[-1])&d.task.eq("forward")]
    inverse=d[d.task.eq("inverse")]
    equilibrium_trace(axes[0,0],f,"forward");title(axes[0,0],"a) Forward HHH+Phy")
    checkpoints(axes[0,1],scores,"forward");title(axes[0,1],"b) Forward checkpoints")
    physics = inverse[inverse.model.eq(NAMES[-1])]
    equilibrium_trace(axes[1,0], physics, "inverse")
    title(axes[1,0], "c) Inverse HHH+Phy")
    saved = inverse.loc[inverse.is_selected.eq(1)].set_index("model")
    assert saved.index.is_unique and set(saved.index) == set(NAMES)
    values = saved.loc[NAMES, "validation_eq"].to_numpy()
    assert np.isfinite(values).all()
    checkpoints(axes[1,1], values, "inverse")
    title(axes[1,1], "d) Inverse checkpoints")
    for ax,region,desc in zip(axes[2],("ground","putlog"),("e) Ground restraints","f) Putlog restraints")):
        configure(ax,"forward");ramp(ax,"forward")
        frame=boundary.merge(f[["epoch","is_selected"]],on="epoch",validate="one_to_one")
        curves(ax,frame,region);checkpoint_marker(ax,frame,region)
        ax.set_ylim(.7e-6,.04);ticks(ax,[1e-6,1e-4,1e-2],["0.000001","0.0001","0.01"])
        ax.set_xlabel("Epoch");ax.set_ylabel("Boundary loss")
        title(ax,desc)
    save(fig,out,"equilibrium_and_support_histories")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path);parser.add_argument("output",type=Path)
    parser.add_argument("--guide",action="store_true")
    a=parser.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    d=pd.read_csv(a.data/"training_curves.csv")
    assert len(d)==6778
    scores=selected_scores(a.data)
    f=d[d.task.eq("forward")&d.model.eq(NAMES[-1])]
    logged=f.loc[f.is_selected.eq(1),"validation_eq"].item()
    np.testing.assert_allclose(scores[-1],logged,rtol=3e-5)
    if a.guide:
        boundary=pd.read_csv(a.data/"forward_boundary_histories.csv")
        guide_plate(d,scores,boundary,a.output)
    else:
        for task in ["forward","inverse"]:
            supervised_panels(d,task,a.output)
        equilibrium_plate(f,scores,"forward",a.output)
        inverse=d[d.task.eq("inverse")]
        selected=inverse.loc[inverse.is_selected.eq(1)].set_index("model")
        assert selected.index.is_unique and set(selected.index)==set(NAMES)
        inverse_scores=selected.loc[NAMES,"validation_eq"].to_numpy()
        assert np.isfinite(inverse_scores).all()
        equilibrium_plate(inverse[inverse.model.eq(NAMES[-1])],inverse_scores,"inverse",a.output)


if __name__=="__main__":main()
