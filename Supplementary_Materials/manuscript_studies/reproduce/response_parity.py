"""Extract complete eligible parity populations and draw an editable two-row figure.

Extract from saved test predictions:
  python response_parity.py extract /path/to/Final_Models data
Draw directly from the portable bin archive and metric CSV:
  python response_parity.py render data figures
Dependencies: NumPy and Matplotlib; extraction additionally requires pandas.
"""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

BINS = 78
ORDER = ["Ux", "Uz", "Ry", "EA", "EI", "Sz"]
TITLES = ["Horizontal displacement", "Vertical displacement", "Rotation",
          "Axial rigidity", "Bending rigidity", "Vertical net force"]
SYMBOLS = ["$U_x$ (mm)", "$U_z$ (mm)", "$R_y$ (mrad)",
           "$EA$ (MN)", "$EI$ (kN m²)", "$S_z$ (kN)"]
NCASES = [1393]*3 + [1418]*3
UNITS = ["mm", "mm", "mrad", "MN", "kN m²", "kN"]
# Asinh linear scales in physical units. Rigidity axes use log spacing.
SOFT = {"Ux":1., "Uz":2., "Ry":3., "Sz":.05}
TICKS = {"Ux":[-100,-10,0,10,100], "Uz":[-100,-10,0,10,100],
         "Ry":[-100,-10,0,10,100], "EA":[1,3,10,30,100],
         "EI":[.3,1,3,10,30], "Sz":[-10,-1,0,1,10]}
PALETTE = ["#c6d7d9","#a1bbbf","#789ea6","#4b808f","#2a6277","#103c52"]
COUNT_EDGES = [1,10,100,1000,10000,100000,np.inf]
INK = "#263239"
MUTED = "#546267"


def transform(name, x):
    if name in SOFT:
        return np.arcsinh(x / SOFT[name])
    return np.log(x)


def stream(path, names):
    import pandas as pd
    return pd.read_csv(path, usecols=names, chunksize=180000)


def prepare(root, dest):
    import pandas as pd
    directory = "A7_hetero_full_phys"
    forward, inverse = root/"forward"/directory, root/"inverse"/directory
    samples = {k: [] for k in ORDER}
    layout_ids = {k: set() for k in ORDER}
    def add(name, chunk, x, y, scale=1.):
        samples[name].append(chunk[[x,y]].to_numpy(np.float64)*scale)
        layout_ids[name].update(chunk.layout.unique())
    targets = ["U1","U3","R2"]
    cols = ["model","split_fp","layout","is_offset"] + [f"{key}_{v}" for key in targets for v in ("true","pred","kept")]
    offset_arrays = []
    for frame in stream(forward/"test_predictions.csv", cols):
        assert frame.model.eq("A7").all() and frame.split_fp.eq("0cefc944b0").all()
        for name,key in zip(ORDER[:3], targets):
            sub = frame[frame[key+"_kept"].eq(1)]
            add(name, sub, key+"_true", key+"_pred")
            if name == "Ux":
                offset_arrays.append(sub.loc[sub.is_offset.eq(1), ["U1_true","U1_pred"]].to_numpy())
    cols = ["model","split_fp","layout","member_id","EA_true_kN","EA_pred_kN","EI_true_kNm2","EI_pred_kNm2"]
    for frame in stream(inverse/"member_predictions.csv", cols):
        assert frame.model.eq("A7").all() and frame.split_fp.eq("c393df66cc").all()
        add("EA", frame, "EA_true_kN", "EA_pred_kN", .001)
        add("EI", frame, "EI_true_kNm2", "EI_pred_kNm2")
    cols = ["model","split_fp","layout","component","supervised","S_true_kN","S_pred_kN"]
    for frame in stream(inverse/"node_predictions.csv", cols):
        assert frame.model.eq("A7").all() and frame.split_fp.eq("c393df66cc").all()
        add("Sz",frame[frame.component.eq("Sz") & frame.supervised.eq(True)],"S_true_kN","S_pred_kN")
    fm_all = pd.read_csv(forward/"metrics.csv").query("space == 'physical'")
    fm = fm_all.query("scope == 'all'").set_index("target")
    im = pd.read_csv(inverse/"metrics.csv").query("scope == 'all'").set_index("component")
    summaries, archive = [], {}
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/"offset_horizontal_accuracy.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["scope","n","R2","RMSE_mm","reference_sd_mm","reference_rms_mm"])
        for group,array in [("all",np.concatenate(samples["Ux"])), ("offset",np.concatenate(offset_arrays))]:
            x,y=array.T
            sd=float(np.std(x))
            rms=float(np.sqrt(np.mean((x-y)**2)))
            score=1-rms**2/sd**2
            saved=fm_all[(fm_all.scope==group)&(fm_all.target=="U1")].iloc[0]
            np.testing.assert_allclose([score,rms],[saved.R2,saved.RMSE],rtol=1e-5)
            assert len(x)==int(saved.n)
            w.writerow([group,len(x),score,rms,sd,float(np.sqrt(np.mean(x**2)))])
    for n,key in enumerate(ORDER):
        a = np.concatenate(samples.pop(key))
        assert np.isfinite(a).all()
        if key not in SOFT:
            assert np.min(a) > 0
        x,y = a.T
        assert len(layout_ids[key]) == NCASES[n]
        r2 = 1-np.sum((y-x)**2)/np.sum((x-np.mean(x))**2)
        rmse = np.sqrt(np.mean((y-x)**2))
        if n<3:
            m = fm.loc[targets[n]]
            np.testing.assert_allclose([r2,rmse], [m.R2,m.RMSE], rtol=3e-6)
        else:
            m = im.loc[key]
            if key == "Sz":
                np.testing.assert_allclose([r2,rmse], [m.R2_phys,m.RMSE_phys], rtol=3e-5)
            else:
                rlog = 1-np.sum((np.log(y)-np.log(x))**2)/np.sum((np.log(x)-np.mean(np.log(x)))**2)
                np.testing.assert_allclose(rlog, m.R2, rtol=3e-5)
        assert len(a)==int(m.n)
        low,high = transform(key, a.min()), transform(key, a.max())
        pad = .012*(high-low)
        edges = np.linspace(low-pad,high+pad,BINS+1)
        h,_,_ = np.histogram2d(transform(key,x),transform(key,y),bins=[edges,edges])
        assert int(h.sum())==len(a)
        archive[key+"_edges"] = edges
        archive[key+"_counts"] = h.astype(np.int64)
        summaries.append([key, UNITS[n], NCASES[n],len(a),a.min(),a.max(),r2,rmse,
                          np.min(x),np.median(x),np.max(x),np.max(h)])
        print(key, "N",len(a),"R2",r2,"RMSE",rmse,"range",a.min(),a.max(),"max bin",h.max(),flush=True)
    np.savez_compressed(dest/"response_parity_cells.npz",**archive)
    with (dest/"response_parity_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["component","unit","n_cases","n_entities","joint_min","joint_max","physical_R2",
                    "physical_RMSE","ref_min","ref_median","ref_max","highest_bin_count"])
        w.writerows(summaries)


def render(data, dest):
    dest.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
                         "pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"case-pooled-parity",
                         "mathtext.fontset":"stix","font.size":8.0,"text.color":INK,
                         "axes.edgecolor":MUTED,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK})
    with (data/"response_parity_metrics.csv").open(encoding="utf-8") as fp:
        stats = {x["component"]:x for x in csv.DictReader(fp)}
    width,height = 170,140
    fig=plt.figure(figsize=(width/25.4,height/25.4))
    def label(x,y,s,**kw):
        fig.text(x/width,1-y/height,s,ha=kw.pop("ha","left"),va="center",**kw)
    def rule(x0,x1,y):
        fig.add_artist(Line2D([x0/width,x1/width],[1-y/height]*2,transform=fig.transFigure,color="black",lw=.55,ls=(0,(3,2))))
    def swatch(x,y,shade):
        fig.add_artist(Rectangle((x/width,1-(y+2.6)/height),3.3/width,2.6/height,transform=fig.transFigure,
                                 facecolor=shade,lw=0))
    xcenter=[35.,88.,141.]
    side=35
    color=ListedColormap(PALETTE)
    # Last edge is larger than every dataset count, including the largest possible single bin.
    norm=BoundaryNorm([*COUNT_EDGES[:-1],10000000],len(PALETTE))
    archive=np.load(data/"response_parity_cells.npz", allow_pickle=False)
    for i,k in enumerate(ORDER):
        row,col=divmod(i,3)
        rowtop=2+63*row
        if col==0:
            rule(.6,169.4,rowtop+.3)
            head = ("Forward response · 1,393 held-out cases" if row==0 else
                    "Inverse identification · 1,418 held-out cases")
            label(1,rowtop+3.8,head,fontsize=9.7,fontweight="bold")
        cx=xcenter[col]
        label(cx,rowtop+10.2,f"({chr(97+i)})  {TITLES[i]}",fontsize=8.25,ha="center",fontweight="bold")
        label(cx,rowtop+14.1,SYMBOLS[i],fontsize=8.2,ha="center")
        left=cx-side/2
        top=rowtop+17.3
        ax=fig.add_axes([left/width,1-(top+side)/height,side/width,side/height])
        h=archive[k+"_counts"]
        edges=archive[k+"_edges"]
        assert h.sum()==int(stats[k]["n_entities"])
        ax.pcolormesh(edges,edges,np.ma.masked_where(h.T<1,h.T),cmap=color,norm=norm,
                      edgecolors="none",linewidth=0,antialiased=False)
        ax.plot([edges[0],edges[-1]],[edges[0],edges[-1]],lw=.68,ls=(0,(2,2)),color="#7b402b")
        ax.set(xlim=(edges[0],edges[-1]),ylim=(edges[0],edges[-1]))
        # Ticks carry the original units although positions follow the plotted transform.
        ticks=np.array(TICKS[k]); loc=transform(k,ticks)
        valid=(loc>=edges[0])&(loc<=edges[-1])
        ticktext=[f"{v:g}".replace("-","−") for v in ticks[valid]]
        ax.set_xticks(loc[valid], labels=ticktext)
        ax.set_yticks(loc[valid], labels=ticktext)
        ax.tick_params(labelsize=7.25,length=2,pad=1.4,width=.5)
        ax.spines[["top","right"]].set_visible(False)
        for sp in ["left","bottom"]:ax.spines[sp].set_linewidth(.6)
        if col==0:ax.set_ylabel("Prediction",fontsize=8.0,labelpad=2.3)
        label(cx,rowtop+59.0,f"$R^2$ = {float(stats[k]['physical_R2']):.3f}    ·    $n$ = {int(stats[k]['n_entities']):,}",
              fontsize=7.65,ha="center")
    rule(.6,169.4,127.0)
    label(1,131.4,"Entries per cell",fontsize=7.8,fontweight="bold")
    for x,shade,txt in zip([26,44,64,86,111,137],PALETTE,["1–9","10–99","100–999","1,000–9,999","10,000–99,999","≥100,000"]):
        swatch(x,130.1,shade)
        label(x+4.3,131.4,txt,fontsize=6.9)
    label(85,136.5,"Reference values on horizontal axes",fontsize=7.7,ha="center")
    from publication_fonts import style_plot
    style_plot(fig)
    fig.savefig(dest/"response_parity.pdf",metadata={"Creator":"Bamboo scaffold response study"})
    fig.savefig(dest/"response_parity.svg")
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["extract","render"])
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    (prepare if a.action=="extract" else render)(a.input,a.output)


if __name__=="__main__":main()

