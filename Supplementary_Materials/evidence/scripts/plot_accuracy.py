"""Render all fifty held-out reference/prediction comparisons from the binned counts."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb
from matplotlib.font_manager import FontProperties,findfont

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"
FIG=ROOT/"figures"
MODELS=["A1","A3","A4","A5","A7"]
LABELS=["GNN","H","HH","HHH","HHH+Phy"]
MODEL_INK=dict(zip(MODELS,["#606568","#cd741d","#37834d","#7254a3","#255f91"]))
UNITS={"Ux":"mm","Uz":"mm","Ry":"mrad","EA":"MN","EI":"kN m²","KUx":"kN/m","KUz":"kN/m",
       "KRy":"kN m/rad","Sx":"kN","Sz":"kN"}
NAMES={"Ux":"Horizontal displacement","Uz":"Vertical displacement","Ry":"Rotation","EA":"Axial rigidity",
       "EI":"Flexural rigidity","KUx":"Horizontal stiffness","KUz":"Vertical stiffness","KRy":"Rotational stiffness",
       "Sx":"Horizontal force","Sz":"Vertical force"}
TICKS={"Ux":[-100,0,100],"Uz":[-100,0,100],"Ry":[-200,0,200],"EA":[2,10,30],
       "EI":[.3,3,30],"KUx":[50,100,300],"KUz":[20,50,100],"KRy":[.001,.03,.5],
       "Sx":[-.1,0,.1],"Sz":[-10,0,10]}
SYMBOLS={"Ux":"Uₓ","Uz":"U_z","Ry":"R_y","EA":"EA","EI":"EI","KUx":"K_Ux","KUz":"K_Uz",
         "KRy":"K_Ry","Sx":"S_x","Sz":"S_z"}
SOFT={"Ux":1.,"Uz":2.,"Ry":3.,"Sx":.001,"Sz":.05}

def draw(task,keys,stem):
    # Reproduction machines can supply Times New Roman as an installed font.
    main_font="Times New Roman" if Path(findfont("Times New Roman",fallback_to_default=True)).stem.lower().startswith("times") else "STIXGeneral"
    plt.rcParams.update({"font.family":"serif","font.serif":[main_font],"pdf.fonttype":42,"svg.fonttype":"none",
                         "mathtext.fontset":"stix","font.size":11.3,"axes.linewidth":.55,
                         "axes.spines.top":False,"axes.spines.right":False,"xtick.major.width":.55,"ytick.major.width":.55})
    head=FontProperties(family="DejaVu Serif",weight="bold",size=11.3 if len(keys)==3 else 12)
    cmap=ListedColormap(["#d8e2df","#aec9c4","#7ca69e","#4c807b","#2d5e60","#173e43"])
    norm=BoundaryNorm([1,10,100,1000,10000,100000,10000000],cmap.N)
    archive=np.load(DATA/(task+"_parity_cells.npz"))
    stats=pd.read_csv(DATA/(task+"_parity_metrics.csv")).set_index(["model","target"])
    marks=[]
    ncol=len(keys)
    fig,axs=plt.subplots(5,ncol,figsize=(7.3,9.0),squeeze=False)
    fig.subplots_adjust(left=.165,right=.98,bottom=.135,top=.93,hspace=.31,wspace=.27)
    for ic,k in enumerate(keys):
        column=stats.xs(k,level='target')
        assert set(column.index)==set(MODELS) and column[['observations','test_cases']].nunique().eq(1).all()
        largest=column.R2.max()
        edge=archive[k+"_edges"]
        ticks=np.array(TICKS[k]); pos=np.arcsinh(ticks/SOFT[k]) if k in SOFT else np.log(ticks)
        for ir,model in enumerate(MODELS):
            ax=axs[ir,ic]; hist=archive[model+"_"+k]
            ax.pcolormesh(edge,edge,np.ma.masked_equal(hist.T,0),cmap=cmap,norm=norm,
                          shading="flat",rasterized=True,zorder=1)
            ax.plot([edge[0],edge[-1]],[edge[0],edge[-1]],color="#282d2b",lw=.6,ls=(0,(3,2.2)),zorder=2)
            ax.set(xlim=(edge[0],edge[-1]),ylim=(edge[0],edge[-1]),aspect="equal")
            ok=(pos>=edge[0]) & (pos<=edge[-1]); labs=[f"{v:g}".replace("-","−") for v in ticks[ok]]
            ax.set_xticks(pos[ok],labs);ax.set_yticks(pos[ok],labs)
            ax.tick_params(length=2.0,pad=2.2,labelsize=11.4,labelbottom=ir==4)
            if ir==0:
                ax.set_title(NAMES[k]+"\n("+UNITS[k]+")",fontproperties=head,pad=7)
            if ic==0:
                ax.annotate(LABELS[ir],(-.51,.51),xycoords="axes fraction",va="center",ha="right",
                            fontproperties=FontProperties(family=main_font,weight="bold",size=12))
            r=stats.loc[(model,k)].R2
            stat=ax.text(.035,.96,f"$R^2$ = {r:.3f}",ha="left",va="top",transform=ax.transAxes,fontsize=10.6)
            if r == largest:
                stat.set_text(r"$R^2$ = ")
                marks.append((ax, stat, model, k, f"{r:.3f}"))
    # The model box belongs to the winning number alone. Leave R² and =
    # in the same type as the other panels and start the value after the prefix.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, prefix, model, target, number in marks:
        advance = prefix.get_window_extent(renderer).width * 72 / fig.dpi
        tint = tuple(.8 + .2*c for c in to_rgb(MODEL_INK[model]))
        ax.annotate(number, xy=(.035,.96), xycoords=ax.transAxes, xytext=(advance,0),
                    textcoords="offset points", ha="left", va="top", fontsize=10.6,
                    color="black", weight="bold", gid=f"best-{target}-{model}",
                    bbox=dict(boxstyle="square,pad=.09", facecolor=tint, edgecolor="none"))
    ref_label={"parity_forward":"FEM response","parity_rigidity":"Assigned rigidity",
               "parity_lashing":"Assigned spring stiffness","parity_force":"FEM net nodal force"}[stem]
    fig.text(.50,.083,ref_label,ha="center",fontsize=13)
    fig.text(.025,.50,"Model prediction",ha="center",va="center",rotation=90,fontsize=13)
    handles=[plt.Rectangle((0,0),1,1,fc=c,ec="none") for c in cmap.colors]
    fig.legend(handles,["1–9","10–99","100–999","1k–9.9k","10k–99k","≥100k"],loc="lower center",
               bbox_to_anchor=(.50,.016),ncol=6,title="Observations per cell",frameon=False,
               columnspacing=.85,handlelength=1.05,handletextpad=.27,fontsize=10.8,title_fontsize=11.5)
    FIG.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","png"):
        fig.savefig(FIG/(stem+"."+ext),dpi=200 if ext=="pdf" else 120)
    plt.close(fig)

if __name__=="__main__":
    draw("forward",["Ux","Uz","Ry"],"parity_forward")
    draw("inverse",["EA","EI"],"parity_rigidity")
    draw("inverse",["KUx","KUz","KRy"],"parity_lashing")
    draw("inverse",["Sx","Sz"],"parity_force")
