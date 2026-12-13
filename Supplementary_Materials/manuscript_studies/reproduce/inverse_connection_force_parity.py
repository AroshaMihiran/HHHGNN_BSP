"""Extract or redraw the inverse connection and horizontal force parity plots.

extract FINAL_MODELS PHYSICS_TEST_METRICS_CSV OUTPUT_DIR
render  DATA_DIR FIGURE_DIR

The portable cell archive contains the entire eligible test population of each
output, binned identically on the prediction and reference axes.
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
import pandas as pd


KEYS = ("KUx", "KUz", "KRy", "Sx")
TITLES = ("Horizontal spring stiffness", "Vertical spring stiffness",
          "Rotational spring stiffness", "Horizontal net force")
SYMBOLS = (r"$K_{Ux}$ (kN/m)", r"$K_{Uz}$ (kN/m)",
           r"$K_{Ry}$ (kN m/rad)", r"$S_x$ (kN)")
TICKS = {"KUx":[25,50,100,200,400], "KUz":[20,40,80,160],
         "KRy":[.001,.01,.1,1], "Sx":[-.1,-.005,0,.005,.1]}
BINS = 78
FORCE_LINEAR_SCALE_KN = .001
PALETTE = ["#c6d7d9","#a1bbbf","#789ea6","#4b808f","#2a6277","#103c52"]
COUNT_EDGES = [1,10,100,1000,10000,100000,10000000]
INK = "#263239"
MUTED = "#546267"
STEM = "inverse_connection_force_parity"


def axis_coordinate(key, x):
    if key == "Sx":
        return np.arcsinh(x / FORCE_LINEAR_SCALE_KN)
    return np.log(x)


def prepare(root, physics_metrics, output):
    ref = pd.read_csv(physics_metrics).set_index("target")
    directory = root/"inverse"/"A7_hetero_full_phys"
    cases = {k: set() for k in KEYS}
    samples = {k: [] for k in KEYS}
    def stream(filename, cols):
        for f in pd.read_csv(directory/filename, usecols=["model","layout","split_fp",*cols],
                             chunksize=150000):
            assert f.model.eq("A7").all() and f.split_fp.eq("c393df66cc").all()
            yield f
    def collect(key, frame, columns):
        samples[key].append(frame[columns].to_numpy(dtype=np.float64))
        cases[key].update(frame.layout.unique())
    for f in stream("link_predictions.csv",["predicted","rigid","link_type","component","k_true","k_pred"]):
        finite = f.loc[f.predicted & ~f.rigid]
        assert set(finite.link_type.unique()) <= {"stand-ledger","bracing-corner","bracing-bracing"}
        for k, group in finite.groupby("component"):
            assert k in KEYS[:3]
            collect(k, group, ["k_true","k_pred"])
    for f in stream("node_predictions.csv",["supervised","component","S_true_kN","S_pred_kN"]):
        collect("Sx",f.loc[f.supervised & f.component.eq("Sx")],["S_true_kN","S_pred_kN"])
    archive = {}
    summary = []
    for key in KEYS:
        pairs = np.concatenate(samples.pop(key))
        assert np.isfinite(pairs).all()
        if key != "Sx":
            assert np.all(pairs>0)
        x,y = pairs.T
        se = (y-x)**2
        r2 = 1-np.sum(se)/np.sum((x-x.mean())**2)
        rmse = np.sqrt(se.mean())
        assert len(x) == ref.loc[key,"observations"]
        assert len(cases[key]) == ref.loc[key,"cases"] == 1418
        np.testing.assert_allclose([r2,rmse],[ref.loc[key,"R2"],ref.loc[key,"RMSE"]],rtol=2e-12)
        limits = axis_coordinate(key,np.array([pairs.min(),pairs.max()]))
        pad = .012*(limits[1]-limits[0])
        edges = np.linspace(limits[0]-pad,limits[1]+pad,BINS+1)
        h,_,_ = np.histogram2d(axis_coordinate(key,x),axis_coordinate(key,y),bins=[edges,edges])
        assert h.sum() == len(x)
        archive[key+"_edges"] = edges
        archive[key+"_counts"] = h.astype(np.int64)
        summary.append(dict(component=key,unit=ref.loc[key,"unit"],test_cases=len(cases[key]),
                            observations=len(x),physical_R2=r2,physical_RMSE=rmse,
                            true_min=x.min(),true_max=x.max(),prediction_min=y.min(),
                            prediction_max=y.max(),highest_bin_count=int(h.max())))
    assert all(cases[k] == cases["KUx"] for k in KEYS)
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/(STEM+"_cells.npz"),**archive)
    table = pd.DataFrame(summary)
    table.to_csv(output/(STEM+"_metrics.csv"),index=False)
    print(table.to_string(index=False))


def render(data, output):
    mpl.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
          "pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"inverse-link-force-parity",
          "mathtext.fontset":"stix","font.size":8.5,"text.color":INK,"axes.edgecolor":MUTED,
          "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK})
    with (data/(STEM+"_metrics.csv")).open(encoding="utf-8") as f:
        stats = {row["component"]:row for row in csv.DictReader(f)}
    archive = np.load(data/(STEM+"_cells.npz"),allow_pickle=False)
    width,height = 143.,132.
    fig = plt.figure(figsize=(width/25.4,height/25.4))
    def label(x,y,s,**kwargs):
        fig.text(x/width,1-y/height,s,ha=kwargs.pop("ha","center"),va="center",**kwargs)
    def rule(y):
        fig.add_artist(Line2D([.02,.98],[1-y/height]*2,transform=fig.transFigure,color="black",lw=.55,ls=(0,(3,2))))
    cmap = ListedColormap(PALETTE)
    norm = BoundaryNorm(COUNT_EDGES,len(PALETTE))
    for i,k in enumerate(KEYS):
        row,col = divmod(i,2)
        cx = (40.,105.)[col]
        top = 1.5+59.2*row
        label(cx,top+2.3,f"({chr(97+i)})  {TITLES[i]}",fontsize=9.2,fontweight="bold")
        label(cx,top+6.8,SYMBOLS[i],fontsize=8.4)
        side = 36.
        ax=fig.add_axes([(cx-side/2)/width,1-(top+10+side)/height,side/width,side/height])
        h,edges = archive[k+"_counts"],archive[k+"_edges"]
        assert h.sum()==int(stats[k]["observations"])
        ax.pcolormesh(edges,edges,np.ma.masked_where(h.T<1,h.T),cmap=cmap,norm=norm,
                      edgecolors="none",linewidth=0,antialiased=False)
        ax.plot([edges[0],edges[-1]],[edges[0],edges[-1]],lw=.7,ls=(0,(2,2)),color="#7b402b")
        ax.set_xlim(edges[0],edges[-1])
        ax.set_ylim(edges[0],edges[-1])
        ticks=np.asarray(TICKS[k]); loc=axis_coordinate(k,ticks)
        valid=(loc>=edges[0])&(loc<=edges[-1])
        tick_text=[f"{v:g}".replace("-","−") for v in ticks[valid]]
        ax.set_xticks(loc[valid],labels=tick_text)
        ax.set_yticks(loc[valid],labels=tick_text)
        ax.tick_params(labelsize=7.5,length=2,pad=1.4,width=.5)
        ax.spines[["top","right"]].set_visible(False)
        for sp in ("bottom","left"):
            ax.spines[sp].set_linewidth(.6)
        if col == 0:
            ax.set_ylabel("Prediction",fontsize=8.5,labelpad=3.3)
        label(cx,top+53.8,f"$R^2$ = {float(stats[k]['physical_R2']):.3f}    ·    $n$ = {int(stats[k]['observations']):,}",
              fontsize=8.0)
    rule(117.)
    # Only include count intervals represented by at least one cell in the four panels.
    max_count = max(int(stats[k]["highest_bin_count"]) for k in KEYS)
    populated = [i for i in range(len(PALETTE)) if COUNT_EDGES[i] <= max_count]
    texts = ["1–9","10–99","100–999","1,000–9,999","10,000–99,999","≥100,000"]
    label(7,122.2,"Entries per cell",ha="left",fontsize=8.3,fontweight="bold")
    for n,i in enumerate(populated):
        pos = 34.+n*21.
        fig.add_artist(Rectangle((pos/width,1-(122.2+1.3)/height),3.5/width,2.6/height,
                                 transform=fig.transFigure,facecolor=PALETTE[i],lw=0))
        label(pos+4.7,122.2,texts[i],ha="left",fontsize=7.7)
    label(width/2,128.5,"Reference values on horizontal axes",fontsize=8.1)
    output.mkdir(parents=True,exist_ok=True)
    from publication_fonts import style_plot
    style_plot(fig)
    for fmt in ("pdf","svg"):
        fig.savefig(output/(STEM+"."+fmt),metadata={"Creator":"Matplotlib","Date":None} if fmt=="svg"
                    else {"Creator":"Matplotlib","CreationDate":None,"ModDate":None})
    plt.close(fig)
    archive.close()


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    ext=sub.add_parser("extract")
    for arg in ("root","physics_metrics","output"):
        ext.add_argument(arg,type=Path)
    rend=sub.add_parser("render")
    for arg in ("data","output"):
        rend.add_argument(arg,type=Path)
    args=p.parse_args()
    if args.command == "extract":
        prepare(args.root,args.physics_metrics,args.output)
    else:
        render(args.data,args.output)
