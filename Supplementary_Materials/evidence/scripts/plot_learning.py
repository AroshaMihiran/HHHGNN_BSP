"""Redraw the ten training/validation histories with the selected checkpoints."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import findfont

root=Path(__file__).resolve().parents[1]
data=pd.read_csv(root/"data/training_curves.csv")
font="Times New Roman" if Path(findfont("Times New Roman")).stem.lower().startswith("times") else "STIXGeneral"
plt.rcParams.update({"font.family":"serif","font.serif":[font],"font.size":11.7,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65})
names=data[data.task.eq("forward")].model.drop_duplicates().tolist()
assert len(names)==5
fig,axs=plt.subplots(5,2,figsize=(7.1,8.2),sharex="col",sharey="col")
fig.subplots_adjust(left=.19,right=.97,bottom=.13,top=.94,hspace=.3,wspace=.28)
for i,(name,label) in enumerate(zip(names,["GNN","H","HH","HHH","HHH+Phy"])):
    for j,task in enumerate(["forward","inverse"]):
        ax=axs[i,j]
        d=data[data.task.eq(task)&data.model.eq(name)].sort_values("epoch")
        c=d[d.is_selected.eq(1)]
        assert len(c)==1
        ax.plot(d.epoch,d.training_mse,color="#3a6d77",lw=.72)
        ax.plot(d.epoch,d.validation_mse,color="#985e36",lw=.72)
        ax.plot(c.epoch,c.validation_mse,"o",ms=5,mec="#222222",mfc="white",mew=1)
        ax.set_yscale("log");ax.grid(axis="y",which="major",lw=.4,color="#d6d8d8")
        ax.minorticks_off()
        if i==0:ax.set_title(task.capitalize(),family="DejaVu Serif",fontweight="bold",size=14)
        if i==4:ax.set_xlabel("Epoch")
        if j==0:ax.text(-.24,.55,label,ha="right",va="center",transform=ax.transAxes,fontsize=13,fontweight="bold")
fig.text(.02,.50,"Supervised mean square error",rotation=90,ha="center",va="center",fontsize=14)
items=[Line2D([],[],color="#3a6d77"),Line2D([],[],color="#985e36"),
       Line2D([],[],linestyle="",marker="o",mec="#222",mfc="white")]
fig.legend(items,["Training","Validation","Selected checkpoint"],loc="lower center",bbox_to_anchor=(.52,.014),ncol=3,frameon=False)
for ext in ["pdf","png"]:fig.savefig(root/"figures"/("learning_histories."+ext),dpi=160)
plt.close(fig)
