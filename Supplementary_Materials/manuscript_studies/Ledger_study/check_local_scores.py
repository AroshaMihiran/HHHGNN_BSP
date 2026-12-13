"""Independent remeasurement of the released ledger tables directly from checkpoint arrays.

Scopes are built from native FEM member family, span number and incidence. This verification
does not import the score, drawing or mesh-builder scripts.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

MODEL={"GNN":"A1","H":"A3","HH":"A4","HHH":"A5","HHH+Phy":"A7"}
MOTION=("rmse_mm","mae_mm","nrmse_pct","nmae_pct")
RIGID=("ei_rmse_knm2","ei_mae_knm2","ei_nrmse_pct","ei_nmae_pct")


def measure(error,scale,weights):
    weights=weights/np.sum(weights)
    rms=float(np.sqrt(np.dot(weights,error**2)))
    mae=float(np.dot(weights,np.abs(error)))
    return np.array([rms,mae,100*rms/scale,100*mae/scale])


def eq_values(array,node_indices,task,model):
    mask=np.zeros(len(array["joint_ids"]),bool)
    mask[node_indices]=True
    if task=="forward":
        row=array["forward_rho_"+model][mask]
    else:
        groups=set(array["eq_group"][mask].tolist())
        is_in=np.array([i in groups for i in range(len(array["inverse_group_rho_"+model]))],dtype=bool)
        row=np.r_[array["inverse_node_rho_"+model][mask],array["inverse_group_rho_"+model][is_in]]
    count=np.isfinite(row).sum(axis=0)
    return sum(float(np.dot(v,v)/len(v)) for col in row.T if len(v:=col[np.isfinite(col)])),count.tolist()


def read_fields(file):
    with np.load(file) as raw:
        return {k:raw[k] for k in raw.files}


def validate(data,geometry,edition=None,workspace=None):
    table=pd.read_csv(data/"ledger_metrics.csv",dtype={"span":str}).set_index(["k","task","model","span"])
    pts=pd.read_csv(data/"ledger_points.csv").set_index(["k","model"])
    profiles=pd.read_csv(data/"ledger_profiles.csv").set_index(["k","task","model","joint_id"]).sort_index()
    ei_profiles=pd.read_csv(data/"ledger_ei_profiles.csv").set_index(["k","model","member_id"]).sort_index()
    assert table.index.is_unique and len(table)==1000 and pts.index.is_unique and len(pts)==50
    assert profiles.index.is_unique and ei_profiles.index.is_unique
    source_root=Path(__file__).resolve().parent/"geometry/source_layout"
    split=pd.read_csv(edition/"data/scaffold_case_splits.csv" if edition else source_root/"test_membership.csv").set_index("layout")
    assert tuple(split.loc["layout_0789_lc5",["forward_split","inverse_split"]])==("test","test")
    case_root=workspace.parent/"DATASET" if workspace else source_root
    original=pd.read_csv(case_root/"layout_0789_lc5/Joint_coordinate_FEM.csv").set_index("Joint_ID")
    assert original.working_load_kN.sum()>1. and original.impact_load_kN.sum()>0
    maxima={}; nchecks={}
    def same(key,left,right):
        a,b=np.broadcast_arrays(np.asarray(left,dtype=float),np.asarray(right,dtype=float))
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Missing data in {key}")
        np.testing.assert_allclose(a,b,rtol=2.e-10,atol=1.e-11,err_msg=key)
        maxima[key]=max(maxima.get(key,0.),float(np.max(np.abs(a-b),initial=0)))
        nchecks[key]=nchecks.get(key,0)+a.size
    audit=[]
    for k in range(10):
        f=read_fields(data/f"fields_k{k:02d}.npz")
        site=list(f["joint_ids"]).index("J1069")
        lash=list(f["link_ids"]).index("L29")
        assert f["working_load"][site]==1 and len(np.nonzero(f["working_load"])[0])==1
        assert np.array_equal(f["native_joint"],np.isin(f["joint_ids"],original.index))
        selected=f["member_type"]=="Ledger_F5"
        ledger_nodes=np.unique(f["beam_ends"][selected])
        pivot=list(f["joint_ids"]).index("J497")
        assert site not in ledger_nodes and pivot in ledger_nodes
        assert f["force_mask"][site,1] and f["eq_group"][site]==f["eq_group"][pivot]
        assert tuple(f["link_ends"][list(f["link_ids"]).index("L371")])==(pivot,site)
        assert np.all(f["link_ends"][lash]==[list(f["joint_ids"]).index("J77"),pivot])
        assert np.all(f["xyz"][site]==f["xyz"][pivot])
        assert np.max(abs(f["fem_motion"][site,1]-f["fem_motion"][pivot,1]))<2e-10
        assert pts.loc[k].joint.eq("J1069").all()
        ref=f["fem_motion"][:,1]*1000.
        ref_ei=f["fem_beam"][:,1]
        if k==0:
            uz_scale=float(ref[ledger_nodes].max()-ref[ledger_nodes].min())
            ei_scale=float(ref_ei[selected].max()-ref_ei[selected].min())
            cfg=json.loads((data/"normalization.json").read_text())
            same("normalizers",[uz_scale,ei_scale],[cfg["uz_range_mm"],cfg["ei_range_knm2"]])
        assert (pd.read_csv(geometry/"meshes"/f"k{k:02}"/"Panel.csv").Loading_kN_per_m2==0).all()
        x=f["xyz"][:,0]-f["xyz"][ledger_nodes,0].min()
        for label in ["all",*map(str,range(1,10))]:
            seg=selected if label=="all" else selected&(f["member_span"]==int(label))
            ends=f["beam_ends"][seg]
            weights=np.abs(np.diff(x[ends],axis=1)).ravel()
            joints=np.unique(ends)
            for engine,mid in MODEL.items():
                for task,field in (("forward","forward_direct_"),("inverse","inverse_motion_")):
                    row=table.loc[(k,task,engine,label)]
                    predicted=f[field+mid][:,1]*1000.
                    options=measure(predicted[joints]-ref[joints],uz_scale,np.ones(len(joints)))
                    same("all-node displacement metrics",options,row[list(MOTION)].to_numpy())
                    eq,number=eq_values(f,joints,task,mid)
                    same("all-node EQ",eq,row["eq_loss"])
                    same("per-component equation counts",number,row[["eq_count_Fx","eq_count_Fz","eq_count_My"]])
                    same("number of displacement observations",len(joints),row["mesh_joints"])
                    if label=="all" and engine=="GNN":
                        audit.append(dict(k=k,task=task,sampling="all",Fx=number[0],Fz=number[1],My=number[2]))
                    if task=="inverse":
                        pred_ei=f["inverse_beam_"+mid][:,1].astype(float)
                        vals=measure(pred_ei[seg]-ref_ei[seg],ei_scale,weights)
                        same("EI metrics",vals,row[list(RIGID)].to_numpy())
                        rms_ref=np.sqrt(np.dot(weights,ref_ei[seg]**2)/weights.sum())
                        same("relative RMS rigidity",[rms_ref,100*vals[0]/rms_ref],row[["ei_reference_rms_knm2","ei_relative_rms_pct"]].to_numpy())
                        if label=="all":
                            cp=pts.loc[(k,engine)]
                            same("point references and coordinate",[f["fem_link"][lash,1],f["fem_force"][site,1],x[site]],
                                 cp[["kz_true","fz_true","x_m"]].to_numpy())
                            same("point predictions at checkpoint precision",[f["inverse_link_"+mid][lash,1],f["inverse_force_"+mid][site,1]],
                                 cp[["kz_pred","fz_pred"]].to_numpy(dtype=np.float32))
                            same("working load plus local gravity",f["fem_force"][site,1],-f["working_load"][site]-f["self_weight"][site])
                            ri=ei_profiles.loc[(k,engine)].reindex(f["member_ids"][seg])
                            same("EI diagram at checkpoint precision",ri.ei_pred_knm2.astype(np.float32),np.asarray(pred_ei[seg]))
                            same("EI reference diagram",ri.ei_ref_knm2,ref_ei[seg])
                    if label=="all":
                        prof=profiles.loc[(k,task,engine)].reindex(f["joint_ids"][joints])
                        same("signed Uz diagram",prof.error_mm,predicted[joints]-ref[joints])
                        same("Uz diagram",prof.uz_pred_mm,predicted[joints])
                        same("Uz reference diagram",prof.uz_ref_mm,ref[joints])
    whole=table.xs("all",level="span").reset_index()
    extremes={}
    for k in [0,9]:
        st={}
        for task in ["forward","inverse"]:
            rows=whole[whole.k.eq(k)&whole.task.eq(task)]
            for measure_name in ["nrmse_pct","eq_loss"]+(["ei_relative_rms_pct"] if task=="inverse" else []):
                row=rows.loc[rows[measure_name].idxmin()]
                st[task+" "+measure_name]={"model":row.model,"value":float(row[measure_name])}
        extremes[str(k)]=st
    report=dict(independent_scope="FEM connectivity and span assignment, using every joint of the current mesh",
        checks=nchecks,max_roundoff=maxima,endpoints=extremes,whole_ledger_equation_counts=audit,
        uz_native_range_mm=uz_scale,ei_native_range_kNm2=ei_scale,
        mesh_levels=10,region_model_rows=1000,inverse_region_rows=500,point_model_rows=50,
        split="layout_0789_lc5 is test/test. The point load is a new controlled condition; evidence from one geometry.",
        source_live_components_kN={"working":float(original.working_load_kN.sum()),"impact":float(original.impact_load_kN.sum())})
    (data/"local_score_checks.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("data","geometry"):cli.add_argument(name,type=Path)
    for name in ("edition","workspace"):cli.add_argument(name,type=Path,nargs="?")
    args=cli.parse_args()
    result=validate(args.data,args.geometry,args.edition,args.workspace.resolve() if args.workspace else None)
    print("Checked 1,000 regional records and 50 force/stiffness pairs; largest difference:",max(result["max_roundoff"].values()))
