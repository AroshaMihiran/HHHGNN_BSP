"""Recover the native test fields and reconstruct six-DOF inverse responses.

Input cases retain their archived geometry, mesh, materials, restraints and load combination.
All coordinates are in m, translations in m, rotations in rad, signed vertical forces in kN.
The default uses the original saved predictions wherever available. For the forward GNN
the archived release contains only case metrics, so inference repeats its CUDA high-precision
settings. --cpu-replay provides a separate checkpoint replay for sensitivity to precision.
"""
import argparse
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  PYTHONDONTWRITEBYTECODE="1")
import numpy as np
import pandas as pd
import torch

CHANNELS = ("Ux", "Uz", "Ry")
TARGETS = ("EI", "KUz", "Sz")
MODELS = ("A1", "A7")
OUTPUTS = ["Disp_U1_m", "Disp_U2_m", "Disp_U3_m", "Rot_R1_rad", "Rot_R2_rad", "Rot_R3_rad"]
REACTIONS = ["React_F1_kN", "React_F2_kN", "React_F3_kN", "React_M1_kNm", "React_M2_kNm", "React_M3_kNm"]


def extract_panels(folder, joints, index, data):
    panels = pd.read_csv(folder/"Panel.csv")
    panels = panels.loc[panels.Loading_kN_per_m2.gt(0)]
    ends = np.column_stack([index.get_indexer(panels[f"Joint_{c}_ID"]) for c in range(1,5)])
    assert np.all(ends >= 0)
    pressure = panels.Loading_kN_per_m2.to_numpy(float)
    width = panels.Width_m.to_numpy(float)
    np.testing.assert_allclose(np.ptp(data["xyz"][ends,1], axis=1),width,atol=2e-6)
    weight = np.ptp(data["xyz"][ends,0], axis=1)*width*pressure
    distributed = np.zeros(len(joints))
    np.add.at(distributed, ends.ravel(), np.repeat(-weight/4,4))
    # Nodal CSV rounds the pressure-lumping result; the remainder comprises point working loads.
    point = data["working_z_kN"]-distributed
    point[abs(point)<1e-5] = 0
    assert point.max() <= 1e-5, float(point.max())
    np.testing.assert_allclose(point+distributed,data["working_z_kN"],atol=1e-5)
    data.update(panel_ends=ends,panel_pressure_kPa=pressure,panel_working_z_kN=distributed,
                point_working_z_kN=point,panel_ids=panels.Panel_ID.to_numpy(str))


def rmse(error):
    return float(np.sqrt(np.mean(np.square(error,dtype=np.float64))))


def motion_scores(motion, truth, mask, ranges):
    return np.array([100000*rmse((motion[:,k]-truth[:,k])[mask[:,k]])/ranges["forward",name]
                     for k,name in enumerate(CHANNELS)])


def one_case(case, folder, sc, bridge, rm, ranges, archived, out, exports):
    print("Reading "+case,flush=True)
    j = pd.read_csv(folder/"Joint_coordinate_FEM.csv")
    m = pd.read_csv(folder/"Member.csv")
    links = pd.read_csv(folder/"Link.csv")
    idx = pd.Index(j.Joint_ID)
    assert idx.is_unique
    obs = pd.read_csv(folder/"Joint_results_FEM.csv",usecols=["Joint_ID","Load_Case",*OUTPUTS,*REACTIONS])
    obs = obs.loc[obs.Load_Case.eq(rm.COMBO)].set_index("Joint_ID",verify_integrity=True).loc[idx].reset_index()
    u = obs[OUTPUTS].to_numpy(float)
    reactions = obs[REACTIONS].to_numpy(float)
    motion = u[:,[0,2,4]]
    base = bridge.solve(j,m,links,rm.COMBO)
    assert base["relative_residual"] < 1e-4
    # Geometry, load signs, reactions and responses must match the independent archived solve.
    np.testing.assert_allclose(base["u"],u,rtol=2e-4,atol=1e-6)
    np.testing.assert_allclose(base["reactions"],reactions,rtol=2e-4,atol=1e-4)
    assert abs((base["loads"][:,2]+reactions[:,2]).sum()) < 1e-4
    free = ~base["restraints"][:,2].astype(bool)
    gravity,working,impact = -j[["self_weight_kN","working_load_kN","impact_load_kN"]].fillna(0).to_numpy(float).T
    live=working+impact
    assert np.all(live[~free]==0) and not j.wind_load_kN.fillna(0).ne(0).any()
    np.testing.assert_allclose(gravity+live,base["loads"][:,2],atol=1e-8)
    fw, inv = sc.fw, sc.inv
    raw = fw.gi.make_graph(fw.defs,j,m,links,tag=case)
    graph = fw.gi.normalise_graph(raw,fw.norm,fw.defs)
    import forward_equilibrium as eq
    physical = eq.build_physics(m,links,j,raw.conn_type,fw.MASK)
    scale=eq.phys_scale(physical,len(j),fw.norm["ysd"].numpy().astype(float)/1000.)
    mask = np.asarray(fw.gi.prediction_mask(j.Connection_Type,fw.MASK),dtype=bool)
    d = inv.make_graph(j,m,links,obs,case)
    assert list(raw.joint_id)==list(d.joint_id)==list(idx)
    assert list(d.member_id)==list(m.Member_ID) and list(d.link_id)==list(links.Link_ID)
    assert not d.has_horizontal
    inv_input = SimpleNamespace(**{col:getattr(d,col) for col in inv.NET_FIELDS})
    beam_ref = rm.physical_beams(m)
    link_ref = links.loc[:,list(rm.SPRINGS)].to_numpy(float)
    force_ref = base["loads"][:,[0,2]]+reactions[:,[0,2]]
    np.testing.assert_allclose(rm.array(d.force_y),force_ref,rtol=2e-6,atol=2e-6)
    data=dict(joint_ids=idx.to_numpy(str),xyz=j[["X","Y","Z"]].to_numpy(float),
              joint_type=j.Connection_Type.to_numpy(str),member_ids=m.Member_ID.to_numpy(str),
              link_ids=links.Link_ID.to_numpy(str),link_type=links.Link_Type.to_numpy(str),
              member_type=m.Member_Type.to_numpy(str),
              beam_ends=np.column_stack([idx.get_indexer(m[c]) for c in ["Start_Joint_ID","End_Joint_ID"]]),
              link_ends=np.column_stack([idx.get_indexer(links[c]) for c in ["Original_Joint_ID","Offset_Joint_ID"]]),
              fem_motion=motion,fem_motion_6=u,fem_beam=beam_ref,fem_link=link_ref,fem_force=force_ref,
              fem_applied=base["loads"],fem_reaction=reactions,restraints=base["restraints"],free_z=free,
              forward_mask=mask,beam_mask=rm.array(d.beam_mask),link_mask=rm.array(d.link_mask),
              force_mask=rm.array(d.force_mask),true_live_z_kN=live,gravity_z_kN=gravity,
              working_z_kN=working,impact_z_kN=impact)
    assert (data["beam_ends"]>=0).all() and (data["link_ends"]>=0).all()
    extract_panels(folder,j,idx,data)
    metrics=[]
    checks=[]
    with torch.inference_mode():
        for model in MODELS:
            print(case+" "+model,flush=True)
            if exports is not None and model=="A7":
                reference=exports["A7","forward"][case].set_index("joint_id",verify_integrity=True).loc[idx]
                scaled=reference[["U1_pred","U3_pred","R2_pred"]].to_numpy(float)
                np.testing.assert_array_equal(mask,reference[["U1_kept","U3_kept","R2_kept"]].to_numpy(bool))
            else:
                device="cuda" if exports is not None else "cpu"
                pred=fw.models[model].network.to(device)(graph.clone().to(device)).cpu()
                scaled=rm.array(pred*fw.norm["ysd"]+fw.norm["ymu"]).astype(float)
            residuals=eq.residuals(physical,scaled/1000.,scale)
            fw_eq=sum(np.mean(residuals[name]["norm"]**2) for name in rm.EQ)
            direct = scaled/1000.
            data["forward_direct_"+model] = direct
            data["forward_motion_"+model] = fw.gi.reconstruct(scaled,j,links,fw.MASK)[0]/1000.
            fw_motion = motion_scores(direct,motion,mask,ranges)
            if exports is None:
                engine=inv.engines[model]
                prediction=engine.net(inv_input)
                b=inv.PH.masked_exp(inv.ID.denorm_beam(prediction["beam"],engine.norm),d.beam_mask)
                l=inv.PH.masked_exp(inv.ID.denorm_link(prediction["link"],d.link_type_id,engine.norm),d.link_mask)
                f=inv.ID.denorm_force(prediction["force"],engine.norm)
                f[:,0]=torch.where(d.restraint[:,0]>.5,f[:,0],0.)
            else:
                b,l,f=saved_inverse(exports,model,case,data)
            residual=inv.PH.equilibrium_rows(d,b[:,0],b[:,1],l,f)
            inv_eq=float(inv.PH.physics_loss(residual)[0])
            if exports is not None:
                saved_rows=exports[model,"equilibrium_rows"][case]
                exact_eq=sum(np.mean(g.rho**2) for _,g in saved_rows.groupby("component"))
                np.testing.assert_allclose(inv_eq,exact_eq,rtol=2e-5,atol=1e-7)
                inv_eq=exact_eq
            b,l,f=rm.array(b),rm.array(l),rm.array(f)
            reconstructed,solve_residual=rm.reconstruction(bridge,j,m,links,d,base,b,l,f)
            inv_motion=motion_scores(reconstructed[:,[0,2,4]],motion,mask,ranges)
            targets=[]
            for name,field,ref,eligible in zip(TARGETS,(b,l,f),(beam_ref,link_ref,force_ref),
                                             (data["beam_mask"],data["link_mask"],data["force_mask"])):
                targets.append(100*rmse((field[:,1]-ref[:,1])[eligible[:,1]])/ranges["inverse",name])
            targets=np.array(targets)
            inv_live=np.where(free,f[:,1]-gravity,np.nan)
            data["inverse_live_z_kN_"+model]=inv_live
            data["inverse_force_"+model]=f
            data["inverse_beam_"+model]=b
            data["inverse_link_"+model]=l
            data["inverse_motion_"+model]=reconstructed[:,[0,2,4]]
            data["inverse_motion_6_"+model]=reconstructed
            data["forward_"+model+"_eq"]=np.array(fw_eq)
            data["inverse_"+model+"_eq"]=np.array(inv_eq)
            data["forward_"+model+"_motion_nrmse"]=fw_motion
            data["inverse_"+model+"_motion_nrmse"]=inv_motion
            data["inverse_"+model+"_target_nrmse"]=targets
            for task,components,values in (("forward",(*CHANNELS,"EQ"),(*fw_motion,fw_eq)),
                                           ("inverse",(*TARGETS,"EQ"),(*targets,inv_eq))):
                for name,value in zip(components,values):
                    historical=archived.loc[(task,"M"+model[1:],case,name)]
                    if exports is not None:
                        # CUDA scatter accumulation can vary slightly by hardware.
                        np.testing.assert_allclose(value,historical,rtol=2e-5,atol=2e-9)
                    checks.append(dict(case=case,model=model,task=task,component=name,
                                       checkpoint=value,archived=historical,abs_difference=abs(value-historical),
                                       relative_difference=abs(value-historical)/abs(historical)))
            left=inv_live-live
            loaded=free&(live!=0)
            off=free&(live==0)
            peak=int(np.argmax(abs(live)))
            metrics.append(dict(case=case,model=model,free_z=free.sum(),live_sites=loaded.sum(),
                                total_working_kN=-working.sum(),total_impact_kN=-impact.sum(),
                                fem_independent_motion_max_diff=float(np.max(abs(base["u"]-u))),
                                fem_relative_residual=base["relative_residual"],return_relative_residual=solve_residual,
                                forward_eq=fw_eq,inverse_eq=inv_eq,
                                **{f"forward_{n}_nrmse":v for n,v in zip(CHANNELS,fw_motion)},
                                **{f"return_{n}_nrmse":v for n,v in zip(CHANNELS,inv_motion)},
                                **{f"inverse_{n}_nrmse":v for n,v in zip(TARGETS,targets)},
                                peak_ref_joint=idx[peak],peak_ref_signed_kN=live[peak],peak_pred_signed_kN=inv_live[peak],
                                free_live_rmse_kN=rmse(left[free]),loaded_live_rmse_kN=rmse(left[loaded]),
                                unloaded_live_rmse_kN=rmse(left[off]),max_unloaded_abs_kN=max(abs(left[off]))))
    pd.DataFrame(metrics).to_csv(out/("scores_"+case+".csv"),index=False)
    pd.DataFrame(checks).to_csv(out/("archive_check_"+case+".csv"),index=False)
    np.savez_compressed(out/("fields_"+case+".npz"),**data)
    print("Saved "+case,flush=True)
    return metrics,checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["workspace","edition","output","selected"]:
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--cpu-replay",action="store_true",help="Independent CPU validation against saved-precision release")
    a=p.parse_args()
    work,edition,out=a.workspace.resolve(),a.edition.resolve(),a.output.resolve()
    out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(edition/"Ledger_study"))
    device_setting=os.environ.get("CUDA_VISIBLE_DEVICES")
    if not a.cpu_replay:
        assert torch.cuda.is_available(), "Archived GNN forward scores require CUDA high precision"
        torch.cuda.init()
    import run_models as rm
    sc,bridge=rm.initialize(work,out,edition)
    tab=pd.read_csv(edition/"data/split_accuracy.csv")
    tab=tab[(tab.model=="M1")&(tab.split=="test")].set_index(["task","target"])
    ranges=(tab.FEM_max-tab.FEM_min).to_dict()
    archived=pd.concat([pd.read_csv(edition/"data"/n) for n in
                       ("normalized_native_cases.csv.gz","vertical_spring_case_errors.csv.gz")])
    archived=archived.set_index(["task","model","case","component"]).value
    splits=pd.read_csv(edition/"data/scaffold_case_splits.csv").set_index("layout")
    selected=pd.read_csv(a.selected).case.tolist()
    exports=None
    if not a.cpu_replay:
        if device_setting is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES",None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"]=device_setting
        torch.set_float32_matmul_precision("high")
        exports=official_exports(work.parents[1]/"BSP_Files/Bamboo_Scaffolding_Project",selected)
    checks=[]
    metrics=[]
    for case in selected:
        assert tuple(splits.loc[case,["forward_split","inverse_split"]])==("test","test")
        rows,comparisons=one_case(case,work.parent/"DATASET"/case,sc,bridge,rm,ranges,archived,out,exports)
        metrics.extend(rows)
        checks.extend(comparisons)
    pd.DataFrame(metrics).to_csv(out/"example_metrics.csv",index=False)
    pd.DataFrame(checks).to_csv(out/"archive_check.csv",index=False)


def export_rows(path, cases):
    """Keep the exact original export precision and joint/member/link ordering."""
    if shutil.which("rg"):
        args=["rg","--no-config","--text","--no-line-number","--no-heading","--color","never","--fixed-strings"]
        for case in cases:
            args.extend(["-e",","+case+","])
        rows=subprocess.run([*args,"--",str(path)],check=True,capture_output=True).stdout
        with path.open("rb") as stream:
            frame=pd.read_csv(io.BytesIO(stream.readline()+rows),float_precision="round_trip")
    else:
        selected=[chunk[chunk.layout.isin(cases)] for chunk in pd.read_csv(
            path,chunksize=200000,float_precision="round_trip")]
        frame=pd.concat(selected,ignore_index=True)
    assert set(frame.layout)==set(cases)
    return {case:group for case,group in frame.groupby("layout")}


def official_exports(project,cases):
    root=project/"models/Final_Models"
    fields={}
    for model,folder in (("A1","A1_graph"),("A7","A7_hetero_full_phys")):
        for field in ("member_predictions","link_predictions","node_predictions","equilibrium_rows"):
            fields[model,field]=export_rows(root/"inverse"/folder/(field+".csv"),cases)
    fields["A7","forward"]=export_rows(root/"forward/A7_hetero_full_phys/test_predictions.csv",cases)
    return fields


def saved_inverse(exports,model,case,data):
    members=exports[model,"member_predictions"][case].set_index("member_id",verify_integrity=True)
    mids=data["member_ids"][data["beam_mask"][:,0]]
    assert set(members.index)==set(mids)
    beam=np.zeros_like(data["fem_beam"],dtype=np.float32)
    beam[data["beam_mask"][:,0]]=members.loc[mids,["EA_pred_kN","EI_pred_kNm2"]].to_numpy()
    links=exports[model,"link_predictions"][case]
    nodal=exports[model,"node_predictions"][case]
    link=np.zeros_like(data["fem_link"],dtype=np.float32)
    forces=np.zeros_like(data["fem_force"],dtype=np.float32)
    for k,name in enumerate(("KUx","KUz","KRy")):
        valid=data["link_mask"][:,k]
        lid=data["link_ids"][valid]
        ch=links[links.predicted & ~links.rigid & links.component.eq(name)].set_index("link_id",verify_integrity=True)
        assert set(lid)==set(ch.index)
        link[valid,k]=ch.loc[lid,"k_pred"]
    for k,name in enumerate(("Sx","Sz")):
        ch=nodal[nodal.component.eq(name)].set_index("joint_id",verify_integrity=True).loc[data["joint_ids"]]
        np.testing.assert_array_equal(data["force_mask"][:,k],ch.supervised)
        forces[:,k]=ch.S_pred_kN
    return tuple(torch.from_numpy(a) for a in (beam,link,forces))


if __name__=="__main__":
    main()


