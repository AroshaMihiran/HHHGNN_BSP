"""Draw scaffold geometry, deformation and the directly predicted inverse quantities."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


MODEL_COLOUR = {"GNN": "#606568", "H": "#cd741d", "HH": "#37834d",
                "HHH": "#7254a3", "HHH+Phy": "#255f91"}
plt.rcParams["pdf.fonttype"] = 42


def projection(xyz):
    az,el=np.deg2rad([25.,15.])
    x,y,z=xyz.T
    return np.column_stack((x*np.cos(az)-y*np.sin(az),
                            z*np.cos(el)-(x*np.sin(az)+y*np.cos(az))*np.sin(el)))


def orientation(fig):
    # The translation directions use the same projection as the scaffold.
    width, height = fig.get_size_inches() * 72
    axis = fig.add_axes([8/width, 6/height, 62/width, 49/height])
    axis.set(xlim=(0,62), ylim=(0,49), aspect="equal")
    axis.axis("off")
    origin = np.array([22.,15.])
    for label, step in zip("XYZ", projection(np.eye(3))):
        end = origin + 25*step
        axis.annotate("", xy=end, xytext=origin,
                      arrowprops=dict(arrowstyle="-|>", lw=.8, color="#243449",
                                      mutation_scale=7, shrinkA=0, shrinkB=0))
        axis.text(*(end + 6*step/np.linalg.norm(step)), label, fontsize=8,
                  ha="center", va="center", color="#243449")


def draw_shapes(joints,members,reference,models,task,scale,layout,output):
    xyz=joints[["X","Y","Z"]].to_numpy()
    index=pd.Index(joints.Joint_ID)
    ends=index.get_indexer(members[["Start_Joint_ID","End_Joint_ID"]].to_numpy().ravel()).reshape(-1,2)
    assert (ends>=0).all()
    def points(motion):
        q=xyz.copy()
        q[:,[0,2]]+=scale*motion[:,:2]
        return projection(q)
    truth=projection(xyz) if reference is None else points(reference)
    reference_name="Undeformed" if reference is None else "FEM"
    plotted={name:points(field) for name,field in models.items()}
    extent=np.vstack([truth,projection(xyz),*plotted.values()])
    lo,hi=extent.min(axis=0),extent.max(axis=0)
    padding=.055*max(hi-lo)
    count=len(models)+1; columns=min(count,3);rows=(count+columns-1)//columns
    fig,axes=plt.subplots(rows,columns,figsize=(3.55*columns,2.95*rows),squeeze=False)
    for ax,(name,values) in zip(axes.flat,[(reference_name,truth),*plotted.items()]):
        if name==reference_name:
            ax.add_collection(LineCollection(projection(xyz)[ends],colors="#c2c7c8",linewidth=.65))
            ax.add_collection(LineCollection(truth[ends],colors="#242d32",linewidth=.85))
        else:
            ax.add_collection(LineCollection(values[ends],colors=MODEL_COLOUR[name],linewidth=1.))
            ax.add_collection(LineCollection(truth[ends],colors="#243449",linewidth=.55,linestyles=(0,(2,2))))
        ax.set(xlim=(lo[0]-padding,hi[0]+padding),ylim=(lo[1]-padding,hi[1]+padding),aspect="equal")
        ax.set_title(name,fontsize=11)
        ax.axis("off")
    for ax in list(axes.flat)[count:]:ax.set_visible(False)
    label="Direct forward prediction" if task=="forward" else "FEM reconstruction from inverse predictions"
    fig.suptitle(f"{layout}  |  {label}",fontsize=13)
    orientation(fig)
    handles=[Line2D([],[],color=MODEL_COLOUR[name],label=name) for name in models]
    handles.append(Line2D([],[],color="#243449",ls="--",label=reference_name))
    if reference is not None:
        handles.append(Line2D([],[],color="#c2c7c8",label="Undeformed (FEM panel)"))
    fig.legend(handles=handles,
               loc="lower center",ncol=len(handles),frameon=False,
               bbox_to_anchor=(.53,.032),fontsize=9, columnspacing=1.25,handlelength=1.7)
    fig.text(.53,.016,f"In-plane translations ×{scale:g}. All panels share the same view and scale.",ha="center",fontsize=8)
    fig.subplots_adjust(left=.025,right=.975,bottom=.14 if rows>1 else .26,
                        top=.85 if rows>1 else .80,hspace=.17,wspace=.07)
    for ext in ("png","pdf"):fig.savefig(output/f"{task}_shapes.{ext}",dpi=180)
    plt.close(fig)


def draw_properties(output, layout, names):
    specs=[("inverse_members","EI_kNm2",r"$EI$ (kN m$^2$)"),
           ("inverse_lashings","KUz_kN_per_m",r"$K_{Uz}$ (kN/m)"),
           ("inverse_forces","Sz_kN",r"$S_z$ (kN)")]
    fig,axes=plt.subplots(3,len(names),figsize=(max(4.,2.28*len(names)+.35),6.1),squeeze=False)
    for row,(file,column,label) in enumerate(specs):
        data=pd.read_csv(Path(output)/(file+".csv")); quan,unit=column.split("_",1)
        x,y=data[f"{quan}_ref_{unit}"],data[f"{quan}_model_{unit}"]
        mask=x.notna()&y.notna()
        low=min(x[mask].min(),y[mask].min());high=max(x[mask].max(),y[mask].max())
        pad=max((high-low)*.046,1e-9)
        for col,name in enumerate(names):
            ax=axes[row,col]; which=mask&data.model.eq(name)
            ax.scatter(x[which],y[which],s=5,alpha=.44,color=MODEL_COLOUR[name],linewidths=0)
            ax.plot([low-pad,high+pad],[low-pad,high+pad],color="#595959",lw=.8,ls="--")
            ax.set(xlim=(low-pad,high+pad),ylim=(low-pad,high+pad),aspect="equal")
            ax.spines[["right","top"]].set_visible(False);ax.tick_params(labelsize=7)
            if col==0:ax.set_ylabel(label+"\nPrediction",fontsize=9)
            if row==2:ax.set_xlabel("Reference",fontsize=9)
            if row==0:ax.set_title(name,fontsize=11)
    fig.suptitle(f"{layout}  |  Inverse identification",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.96))
    for ext in ("png","pdf"):fig.savefig(Path(output)/f"inverse_identification.{ext}",dpi=180)
    plt.close(fig)
