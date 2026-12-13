"""Whole-scaffold and joint-level tables for the point-loaded scaffold.

Run with the ledger study data folder and the manuscript_studies/data folder.
The movement mask and the physical test-set ranges match Figures 9 to 11.
"""
import numpy as np
import pandas as pd
from pathlib import Path

MODELS={"A1":"GNN","A3":"H","A4":"HH","A5":"HHH","A7":"HHH+Phy"}
MOTION=("Ux","Uz","Ry")


def compute(raw, data):
    with np.load(raw/"fields_k00.npz") as file:
        fields=dict(file)
    results=pd.read_csv(raw/"scores_k00.csv").set_index(["task","model"],verify_integrity=True)
    limits=pd.read_csv(data/"split_accuracy.csv").query("split=='test' and model=='M1'").set_index(["task","target"])
    widths=limits.FEM_max-limits.FEM_min
    truth=fields["fem_motion"]
    mask=fields["forward_mask"]
    bracing=np.char.startswith(fields["joint_type"],"bracing-")
    assert bracing.sum()==34 and mask[bracing].all()
    # Only the transom-end offsets are excluded from all three forward targets.
    unsupervised=~mask.any(1)
    np.testing.assert_array_equal(unsupervised,fields["joint_type"]=="transom-ledger-offset")
    j77,j497,j1069,j1361=[np.flatnonzero(fields["joint_ids"]==x).item() for x in ("J77","J497","J1069","J1361")]
    assert j1361==truth[:,1].argmin()
    l29=np.flatnonzero(fields["link_ids"]=="L29").item()
    assert fields["link_mask"][l29,1] and fields["force_mask"][j1069,1]
    disp_scale=np.array([widths["forward",c] for c in MOTION])
    records=[]
    local=[]
    brace=[]
    diagnostic=[]
    def add_local(task,name,motion,stiffness,errors):
        local.append((task,name,-1000*motion[j497,1],1000*(motion[j77,1]-motion[j497,1]),
                      -1000*motion[j1361,1],stiffness,*errors))
    add_local("reference","FEM",truth,fields["fem_link"][l29,1],(np.nan,)*3)
    for task in ("forward","inverse"):
        for model,name in MODELS.items():
            motion=fields[task+"_motion_"+model]
            delta=1000*(motion-truth)
            for i,c in enumerate(MOTION):
                err=delta[mask[:,i],i]
                rmse=np.sqrt(np.mean(err**2))
                scale=disp_scale[i]
                records.append((task,name,c,len(err),rmse,("mm","mm","mrad")[i],scale,100*rmse/scale))
            if task=="inverse":
                for key,group,unit in [("EI","beam","kN m2"),("KUz","link","kN/m"),("Sz","force","kN")]:
                    selected=fields[group+"_mask"][:,1]
                    err=fields["inverse_"+group+"_"+model][selected,1]-fields["fem_"+group][selected,1]
                    rmse=np.sqrt(np.mean(err**2))
                    scale=widths[task,key]
                    records.append((task,name,key,len(err),rmse,unit,scale,100*rmse/scale))
                stiffness=float(fields["inverse_link_"+model][l29,1])
            else:
                stiffness=np.nan
                # Sensitivity diagnostic only, excluded from the scored panels.
                # Apply the unmasked pointwise error to unscored transom ends.
                scaled=(motion-truth)/np.sqrt(np.mean(truth**2,axis=0))
                sq=scaled[unsupervised]**2
                values=100*np.sqrt(sq.mean(axis=1))
                diagnostic.append((name,len(values),*np.percentile(values,[50,95,100]),(values>100).sum(),
                                   100*sq[:,2].sum()/sq.sum()))
            records.append((task,name,"EQ",np.nan,np.nan,"dimensionless",np.nan,results.loc[(task,model),"eq"]))
            rms=np.sqrt(np.mean(delta[bracing]**2,axis=0))
            brace.append((task,name,bracing.sum(),*rms,*(100*rms/disp_scale)))
            add_local(task,name,motion,stiffness,100*rms/disp_scale)
    for file,rows,cols in [
            ("spatial_case_metrics",records,"task,model,component,n,rmse,physical_unit,range,display_value"),
            ("spatial_loaded_lashing_and_brace",local,"task,model,J497_sag_mm,L29_relative_down_mm,J1361_sag_mm,L29_KUz_kN_m,brace_Ux_NRMSE,brace_Uz_NRMSE,brace_Ry_NRMSE"),
            ("brace_horizontal_worked",brace,"task,model,n,Ux_RMSE_mm,Uz_RMSE_mm,Ry_RMSE_mrad,Ux_NRMSE,Uz_NRMSE,Ry_NRMSE"),
            ("spatial_transom_diagnostic",diagnostic,"model,unscored_offsets,old_score_median_pct,old_p95_pct,old_max_pct,old_over_100,old_error_rotation_percentage")]:
        pd.DataFrame(rows,columns=cols.split(",")).to_csv(data/(file+".csv"),index=False)


def winners(raw,data):
    results=pd.read_csv(raw/"ledger_metrics.csv",dtype={"span":str}).query("span=='all'")
    assert len(results)==100
    rows=[]
    for (k,task),part in results.groupby(["k","task"]):
        for key in ["nrmse_pct","nmae_pct","eq_loss"]+(["ei_relative_rms_pct"] if task=="inverse" else []):
            best=part.loc[part[key].idxmin()]
            rows.append((k,task,key,best.model,best[key]))
    pd.DataFrame(rows,columns=["refinement","task","metric","lowest_model","lowest_score"]).to_csv(
        data/"ledger_refinement_winners.csv",index=False)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("data",type=Path)
    a=p.parse_args()
    compute(a.raw,a.data)
    winners(a.raw,a.data)
