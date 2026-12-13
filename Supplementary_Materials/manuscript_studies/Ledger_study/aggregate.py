"""Compute spatial scores on the one point-loaded ledger from physical checkpoint and FEM fields."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = dict(A1="GNN", A3="H", A4="HH", A5="HHH", A7="HHH+Phy")


def indices(keys, names):
    result = pd.Index(keys).get_indexer(names)
    assert (result >= 0).all() and len(set(result)) == len(result)
    return result


def union(groups):
    return list(dict.fromkeys(v for group in groups for v in group))


def errors(pred, ref, scale, weights=None):
    assert scale > 0 and len(pred) > 0
    d = np.asarray(pred, dtype=float) - ref
    assert np.isfinite(d).all()
    rmse = float(np.sqrt(np.average(d*d, weights=weights)))
    mae = float(np.average(np.abs(d), weights=weights))
    return rmse, mae, 100*rmse/scale, 100*mae/scale


def balance(f, model, task, nodes):
    if task == "forward":
        terms = f["forward_rho_"+model][nodes]
    else:
        groups = np.unique(f["eq_group"][nodes])
        groups = groups[groups >= 0]
        terms = np.vstack((f["inverse_node_rho_"+model][nodes], f["inverse_group_rho_"+model][groups]))
    assert not np.isinf(terms).any()
    counts = np.isfinite(terms).sum(axis=0)
    means = np.divide(np.nansum(terms**2, axis=0), counts, out=np.zeros(3), where=counts>0)
    return (float(means.sum()) if counts.any() else np.nan), counts


def table(f, meta, k, uz_range, ei_range, collector):
    profiles, metrics, spans, points, elements = collector
    scope = [(str(i), meta["span_joints"][str(i)], meta["span_members"][str(i)]) for i in range(1,10)]
    scope += [("all", union(s[1] for s in scope),union(s[2] for s in scope))]
    ledger_nodes = indices(f["joint_ids"],scope[-1][1])
    xs = f["xyz"][:,0]
    xs = xs - xs[ledger_nodes].min()
    assert np.all(np.diff(xs[ledger_nodes])>0)
    site = indices(f["joint_ids"],[meta["load_joint"]])[0]
    lash = indices(f["link_ids"],[meta["lashing"]])[0]
    truth = f["fem_motion"][:,1]*1000
    assert f["link_mask"][lash,1] and f["force_mask"][site,1]
    assert site not in ledger_nodes and f["working_load"][site]==1
    assert meta["ledger_joint"] in scope[-1][1] and meta["load_joint"]=="J1069"
    for label,joint_names,member_names in scope:
        nodes = indices(f["joint_ids"],joint_names)
        beams = indices(f["member_ids"],member_names)
        fixed = nodes[np.asarray(f["native_joint"][nodes],dtype=bool)]
        assert np.all(f["forward_mask"][nodes,1]) and np.all(f["beam_mask"][beams,1])
        ends = f["beam_ends"][beams]
        weight = np.linalg.norm(f["xyz"][ends[:,1]] - f["xyz"][ends[:,0]],axis=1)
        assert len(nodes)==len(beams)+1 and np.isclose(weight.sum(),np.ptp(xs[nodes]))
        assigned_ei = f["fem_beam"][beams,1]
        reference_rms = float(np.sqrt(np.average(assigned_ei**2, weights=weight)))
        assert reference_rms > 0
        if label != "all":
            spans.append(dict(k=k,span=label,x0_m=xs[nodes].min(),x1_m=xs[nodes].max(),
                              elements=len(beams),native_elements=len(fixed)-1))
        for mid,model in MODELS.items():
            for task in ("forward","inverse"):
                key = "forward_direct_" if task=="forward" else "inverse_motion_"
                pred = f[key+mid][:,1]*1000
                r,m,nr,nm = errors(pred[nodes],truth[nodes],uz_range)
                eq, counts = balance(f,mid,task,nodes)
                rec = dict(task=task,k=k,model=model,span=label,rmse_mm=r,mae_mm=m,nrmse_pct=nr,nmae_pct=nm,
                           eq_loss=eq,eq_count_Fx=counts[0],eq_count_Fz=counts[1],eq_count_My=counts[2],
                           mesh_joints=len(nodes))
                if task=="inverse":
                    ep = f["inverse_beam_"+mid][beams,1]
                    rmse,mae,nrmse,nmae = errors(ep,assigned_ei,ei_range,weight)
                    rec.update(ei_rmse_knm2=rmse, ei_mae_knm2=mae,
                               ei_nrmse_pct=nrmse, ei_nmae_pct=nmae,
                               ei_reference_rms_knm2=reference_rms,
                               ei_relative_rms_pct=100*rmse/reference_rms)
                    if label!="all":
                        for idx,ends_i,val,estimate in zip(beams,ends,assigned_ei,ep):
                            pair=sorted(xs[ends_i])
                            elements.append(dict(k=k,span=label,model=model,member_id=f["member_ids"][idx],
                                                 x0_m=pair[0],x1_m=pair[1],ei_ref_knm2=val,ei_pred_knm2=estimate))
                metrics.append(rec)
                if label=="all":
                    for ix in nodes:
                        profiles.append(dict(task=task,k=k,model=model,joint_id=f["joint_ids"][ix],
                                             x_m=xs[ix],original=bool(f["native_joint"][ix]),
                                             uz_ref_mm=truth[ix],uz_pred_mm=pred[ix],error_mm=pred[ix]-truth[ix]))
            if label=="all":
                points.append(dict(k=k,model=model,x_m=xs[site],joint=meta["load_joint"],lashing=meta["lashing"],
                                   kz_true=f["fem_link"][lash,1],kz_pred=f["inverse_link_"+mid][lash,1],
                                   fz_true=f["fem_force"][site,1],fz_pred=f["inverse_force_"+mid][site,1],
                                   applied_working_fz_kN=-1.))


def main(data,geometry):
    sets=([],[],[],[],[])
    for k in range(10):
        meta=json.loads((geometry/"meshes"/f"k{k:02}"/"geometry.json").read_text())
        with np.load(data/f"fields_k{k:02}.npz",allow_pickle=False) as archive:
            f=dict(archive)
        if k==0:
            nodes=indices(f["joint_ids"],union(meta["span_joints"].values()))
            beams=indices(f["member_ids"],union(meta["span_members"].values()))
            urange=float(np.ptp(f["fem_motion"][nodes,1])*1000)
            erange=float(np.ptp(f["fem_beam"][beams,1]))
            assert erange>0 and urange>0 and len(nodes)==41 and len(beams)==40
        table(f,meta,k,urange,erange,sets)
    for title,rows in zip(("profiles","metrics","spans","points","ei_profiles"),sets):
        frame=pd.DataFrame(rows)
        if title=="metrics": assert len(frame)==1000 and np.isfinite(frame.eq_loss).all()
        if title=="points":
            for key in ("kz","fz"):
                diff=frame[key+"_pred"]-frame[key+"_true"]
                frame[key+"_error"]=diff
                frame[key+"_abs_error_pct"]=100*diff.abs()/frame[key+"_true"].abs()
        frame.to_csv(data/f"ledger_{title}.csv",index=False)
    meta = dict(uz_range_mm=urange,ei_range_knm2=erange,normalization="range-normalized scores use fixed native whole-ledger ranges; relative RMS rigidity errors use the length-weighted reference RMS for each region",
                profiles="signed vertical response on the full current mesh; positive Z up",
                displacement_population="all distinct ledger joints on the current mesh, including the endpoints of the selected region",
                rigidities="ei_rmse_knm2 and ei_mae_knm2 use physical EI and element-length weights. Figure 15 uses ei_relative_rms_pct = 100 * ei_rmse_knm2 / ei_reference_rms_knm2. The reference RMS uses the assigned EI and element lengths within the indicated span or the entire ledger. The supplemental ei_nrmse_pct and ei_nmae_pct use ei_range_knm2 as the denominator.",
                equilibrium="sum of component means of original squared normalized residuals; all valid current joints plus eligible inverse groups intersecting those joints; each group appears once per region; no rows means unavailable",
                point="signed vertical net nodal force at transom J1069 including its gravity, and finite vertical stiffness of L29 between ledger J497 and standard J77")
    (data/"normalization.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(meta)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("geometry",type=Path)
    opts=parser.parse_args()
    main(opts.data,opts.geometry)
