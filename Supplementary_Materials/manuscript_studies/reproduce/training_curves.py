"""Rebuild learning-curve plates from the supplied training history extract.

python training_curves.py data/training_curves.csv figures
To recreate the extract and verify it against the frozen checkpoints:
python training_curves.py data/training_curves.csv figures --models PATH/Final_Models --checkpoints data/checkpoints.json

NumPy and Matplotlib are required. Only archived training and validation records
are read. No held-out prediction or evaluation scores enter these figures.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
import numpy as np

NAMES={"1":"Local graph","3":"Element\u2013link","4":"Span hierarchy",
       "5":"Member hierarchy","7":"Member + physics"}
PAPER_MODELS={"forward":("1","3","4","5","7"),"inverse":("1","3","4","5","7")}
T_COLOR="#33688b"
V_COLOR="#a3472b"
SHADE="#e9e7de"
mpl.rcParams.update({
    "font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
    "font.size":8.5,"svg.fonttype":"none","pdf.fonttype":42,
    "svg.hashsalt":"supervised-epoch-curves","mathtext.fontset":"stix",
    "axes.linewidth":.6,"text.color":"#25292a","axes.edgecolor":"#4a5254",
})


def digest(path):
    hasher=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_rows(path):
    with path.open(newline="",encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_rows(path,rows):
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def equilibrium(row,prefix):
    fields=[row[prefix+"_"+term] for term in ("Fx","Fz","My")]
    if all(x=="" for x in fields):
        return None
    assert all(x!="" for x in fields)
    return sum(float(x) for x in fields)


def export_losses(final_models,checkpoint_manifest,destination):
    manifest=json.loads(checkpoint_manifest.read_text("utf8"))
    data=[]
    provenance=[]
    for fit in manifest:
        task=fit["task"]
        name=NAMES[fit["label"][-1]]
        checkpoint=final_models/fit["checkpoint"]
        assert digest(checkpoint)==fit["sha256"]
        history=checkpoint.parent/"loss_history.csv"
        rows=read_rows(history)
        epochs=[int(row["epoch"]) for row in rows]
        assert epochs==list(range(1,len(rows)+1))
        # A separate runtime ledger confirms the training duration.
        timing=json.loads((checkpoint.parent/"training_runtime.json").read_text("utf8"))
        assert timing["timed_unique_epochs"]==len(rows)
        selected=fit["selected_epoch"]
        weight=np.array([float(r["lam"]) for r in rows])
        physics=(name=="Member + physics")
        start=int(np.flatnonzero(weight>0)[0]+1) if physics else None
        full=int(np.flatnonzero(weight>=1)[0]+1) if physics else None
        keys=("tr_TOT","va_TOT") if task=="forward" else ("tr_SUP","va_SUP")
        scored=np.array([float(r[keys[1]]) for r in rows])
        first=full or 1
        assert selected==first+int(np.argmin(scored[first-1:]))
        if physics:
            assert (start,full)=={"forward":(230,329),"inverse":(62,161)}[task]
        for row,epoch in zip(rows,epochs):
            sup=[float(row[k]) for k in keys]
            if task=="forward":
                for prefix,expected in zip(("tr","va"),sup):
                    component=np.mean([float(row[prefix+"_"+c]) for c in ("U1","U3","R2")])
                    assert np.isclose(component,expected,rtol=5e-6)
            eq=[equilibrium(row,k) for k in ("tr","va")]
            if physics and task=="forward" and eq[0] is not None:
                for prefix,value in zip(("tr","va"),eq):
                    assert np.isclose(3*value,float(row[prefix+"_PHYS"]),rtol=5e-6)
            if task=="inverse" and eq[1] is not None:
                assert np.isclose(eq[1],float(row["va_EQ"]),rtol=5e-6)
            data.append(dict(task=task,model=name,epoch=epoch,training_mse=sup[0],
                             validation_mse=sup[1],training_eq=eq[0],validation_eq=eq[1],
                             equilibrium_ramp_fraction=float(row["lam"]),
                             is_selected=int(epoch==selected)))
        provenance.append(dict(task=task,model=name,history=history.relative_to(final_models).as_posix(),
                               history_sha256=digest(history),checkpoint_sha256=fit["sha256"],
                               split_fingerprint=fit["split_fingerprint"],seed=fit["seed"],
                               first_epoch=epochs[0],last_epoch=epochs[-1],selected_epoch=selected,
                               selected_validation_mse=scored[selected-1],
                               equilibrium_first_positive=start,equilibrium_first_full=full))
    assert len(data)==6778 and len(provenance)==10
    write_rows(destination,data)
    write_rows(destination.with_name("training_curves_provenance.csv"),provenance)


def values(rows,key):
    return np.array([float(r[key]) if r[key]!="" else np.nan for r in rows])


def figure(task,model_rows,out):
    forward=task=="forward"
    cols=3
    fig,axes=plt.subplots(2,cols,figsize=(169/25.4,(112 if forward else 110)/25.4))
    fig.subplots_adjust(left=.11,right=.972,top=.824,bottom=.137,wspace=.38 if forward else .30,
                        hspace=.70)
    handles=[
        Line2D([],[],color=T_COLOR,lw=1.15,label="Training"),
        Line2D([],[],color=V_COLOR,lw=1.0,linestyle=(0,(3,1.6)),label="Validation"),
        Line2D([],[],marker="o",markersize=4.6,mfc="white",mec="#212121",mew=.85,
               linestyle="none",label="Selected epoch"),
        Patch(facecolor=SHADE,edgecolor="none",label="Equilibrium-weight ramp"),
    ]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.52,.994),frameon=False,
               ncol=4,fontsize=8.5,handlelength=1.65,columnspacing=1.12,handletextpad=.35)
    display=dict(zip([NAMES[k] for k in PAPER_MODELS[task]], ["GNN","H","HH","HHH","HHH+Phy"]))
    models=[NAMES[k] for k in PAPER_MODELS[task]]+["Member + physics"]
    xlimit=1000 if forward else 500
    for j,(ax,model) in enumerate(zip(axes.flat,models)):
        eq=(j==len(models)-1)
        arr=model_rows[task,model]
        epoch=values(arr,"epoch").astype(int)
        selected=values(arr,"is_selected")==1
        assert selected.sum()==1
        suffix="eq" if eq else "mse"
        train=values(arr,"training_"+suffix)
        val=values(arr,"validation_"+suffix)
        physics=(model=="Member + physics")
        if physics:
            lam=values(arr,"equilibrium_ramp_fraction")
            ax.axvspan(epoch[lam>0][0],epoch[lam>=1][0],color=SHADE,lw=0,zorder=0)
        ax.plot(epoch,train,color=T_COLOR,lw=.74,zorder=2)
        ax.plot(epoch,val,color=V_COLOR,lw=.79,linestyle=(0,(3,1.5)),zorder=3)
        ax.scatter(epoch[selected],val[selected],s=19,marker="o",facecolor="white",
                   edgecolor="#242728",lw=.78,zorder=5,clip_on=False)
        ax.set_title("("+chr(97+j)+")  "+("Equilibrium error" if eq else display[model]),
                     loc="left",fontsize=9.1,pad=5,weight="bold")
        if j%cols==0:
            ax.set_ylabel("Supervised MSE",fontsize=8.5,labelpad=3)
        ax.text(.97,.94,f"Epoch {epoch[selected][0]:,}",fontsize=7.9,
                transform=ax.transAxes,va="top",ha="right")
        ax.set_xlim(-.012*xlimit,1.012*xlimit)
        ax.set_xticks([0,500,1000] if forward else [0,250,500])
        ax.set_yscale("log")
        if forward and not eq:
            ax.set_ylim(.013,1.15);ticks=[.02,.05,.1,.2,.5,1]
        elif not eq:
            ax.set_ylim(.08,1.15);ticks=[.1,.2,.5,1]
        elif forward:
            ax.set_ylim(.00014,.0035);ticks=[.0002,.0005,.001,.002]
        else:
            ax.set_ylim(.006,.35);ticks=[.01,.03,.1,.3]
        for line in [train,val]:
            valid=line[np.isfinite(line)]
            assert valid.min()>=ax.get_ylim()[0] and valid.max()<=ax.get_ylim()[1],(task,eq,valid.min(),valid.max(),ax.get_ylim())
        ax.set_yticks(ticks,labels=[format(v,"g") for v in ticks])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y",which="major",color="#d8ddde",lw=.42)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8,width=.5,length=2.3,pad=2)
        ax.set_axisbelow(True)
    fig.text(.53,.045,"Epoch",ha="center",fontsize=9)
    stem=task+"_training_curves"
    from publication_fonts import style_plot
    style_plot(fig)
    fig.savefig(out/(stem+".pdf"),metadata={"Creator":"Bamboo scaffold study"})
    fig.savefig(out/(stem+".svg"))
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("history",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--models",type=Path)
    ap.add_argument("--checkpoints",type=Path)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.models:
        assert args.checkpoints is not None
        export_losses(args.models,args.checkpoints,args.history)
    grouped={}
    for row in read_rows(args.history):
        grouped.setdefault((row["task"],row["model"]),[]).append(row)
    for task in PAPER_MODELS:
        figure(task,grouped,args.out)


if __name__=="__main__":
    main()

