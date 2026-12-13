"""Draw the native 0789 population markers, forward response and inverse reconstruction."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS=dict(A1="GNN",A3="H",A4="HH",A5="HHH",A7="HHH+Phy")


def rms(d):
    return float(np.sqrt(np.mean(np.asarray(d,dtype=float)**2)))


def assemble(raw, edition):
    sys.path.insert(0,str(edition/"reproduce"))
    import native_boxes, plot_scaffold_examples as plots
    from journal_scaffold_elevations import make_figure
    fig=edition/"figures"
    data=edition/"data"
    summary=[]; markers=[]
    with np.load(raw/"fields_k00.npz") as file:
        src=dict(file)
    truth=src["fem_motion"]
    scores=pd.read_csv(raw/"scores_k00.csv").set_index(["task","model"],verify_integrity=True)
    fields=plots.scoring_fields(src,scores,pd.read_csv(data/"split_accuracy.csv"))
    point_idx=int(np.flatnonzero(src["joint_ids"]=="J1069").item())
    assert np.flatnonzero(src["working_load"]).tolist()==[point_idx]
    assert np.isclose(src["working_load"][point_idx],1.)
    peak=int(np.argmin(truth[:,1]))
    for model,name in MODELS.items():
        idx=model[-1]
        for task in ("forward","inverse"):
            shape=src[f"{task}_motion_{model}"]
            rz=shape[:,1]-truth[:,1]
            ei_mask=src["beam_mask"][:,1]; lk_mask=src["link_mask"][:,1]; fz_mask=src["force_mask"][:,1]
            log_ei=np.log(src["inverse_beam_"+model][ei_mask,1]/src["fem_beam"][ei_mask,1])
            log_k=np.log(src["inverse_link_"+model][lk_mask,1]/src["fem_link"][lk_mask,1])
            fz=src["inverse_force_"+model][fz_mask,1]-src["fem_force"][fz_mask,1]
            eq=float(scores.loc[(task,model),"eq"])
            prefix=task+"_"
            for key,value in dict(layout=np.array("layout_0789_lc5"),reference=truth,xyz=src["xyz"],
                                  beams=src["beam_ends"],links=src["link_ends"],
                                  panels=np.empty((0,4),dtype=int),points=np.array([point_idx]),
                                  joint_ids=src["joint_ids"]).items():
                fields[prefix+key]=value
            fields[prefix+model]=shape
            rec=dict(task=task,model=name,uz_rmse_mm=rms(rz)*1000,ux_rmse_mm=1000*rms(shape[:,0]-truth[:,0]),
                     ry_rmse_mrad=1000*rms(shape[:,2]-truth[:,2]),peak_joint=src["joint_ids"][peak],
                     peak_fem_mm=1000*truth[peak,1],peak_predicted_mm=1000*shape[peak,1],EQ=eq)
            mark=dict(task=task,model="M"+idx)
            if task=="forward":
                direct=src["forward_direct_"+model]
                for i,key in enumerate(["Ux","Uz","Ry"]):
                    mask=src["forward_mask"][:,i]
                    markers.append(dict(**mark,target=key,n=int(sum(mask)),rmse_or_eq=1000*rms(direct[mask,i]-truth[mask,i])))
            else:
                fields[prefix+model+"_identification"]=np.array([rms(log_ei),rms(log_k),rms(fz)])
                rec.update(logEI_rmse=rms(log_ei),logKUz_rmse=rms(log_k),Sz_rmse_kN=rms(fz))
                for key,error in [("EI",src["inverse_beam_"+model][ei_mask,1]-src["fem_beam"][ei_mask,1]),
                                  ("KUz",src["inverse_link_"+model][lk_mask,1]-src["fem_link"][lk_mask,1]),("Sz",fz)]:
                    markers.append(dict(**mark,target=key,n=len(error),rmse_or_eq=rms(error)))
            markers.append(dict(**mark,target="EQ",n=np.nan,rmse_or_eq=eq))
            summary.append(rec)
    pd.DataFrame(summary).to_csv(data/"native_0789_motion.csv",index=False)
    pd.DataFrame(markers).to_csv(data/"controlled_0789_case_errors.csv",index=False)
    np.savez_compressed(data/"scaffold_example_fields.npz",**fields)
    from spatial_tables import compute
    compute(raw, data)
    with plt.rc_context():
        native_boxes.draw(data,fig)
    for name in ["native_box_quantiles.csv","controlled_0789_box_positions.csv"]:
        (data/name).write_bytes((fig/name).read_bytes())
        (fig/name).unlink()
    with plt.rc_context({"font.family":"DejaVu Serif","pdf.fonttype":42,"svg.fonttype":"none"}):
        for task in ("forward","inverse"):
            make_figure(task,fields,fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("edition",type=Path)
    args=p.parse_args()
    assemble(args.raw,args.edition)
