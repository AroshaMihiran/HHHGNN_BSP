"""Replay all ten point-loaded meshes with the bundled checkpoints and 3D FEM solver."""
from argparse import ArgumentParser
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd

import aggregate
import check_local_scores
from portable_paths import supplementary

STUDY=Path(__file__).resolve().parent


def fresh(supplement,geometry,out):
    import torch
    from run_models import physical_beams, reconstruction, observations
    spec=importlib.util.spec_from_file_location("reviewer_inference",supplement/"run_models.py")
    app=importlib.util.module_from_spec(spec);spec.loader.exec_module(app)
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    records=json.loads((supplement/"models/checkpoints.json").read_text())
    net={task:{name:app.checkpoint(task,name,records) for name in app.MODELS} for task in ("forward","inverse")}
    bridge=app.FEMBridge(supplement/"code/fem_solver.py",nu=.35,kappa=.5)
    native=pd.read_csv(geometry/"meshes/k00/Joint_coordinate_FEM.csv",usecols=["Joint_ID"]).Joint_ID
    timings=[]
    for k in range(10):
        mesh=geometry/"meshes"/f"k{k:02d}"
        j,m,l=[pd.read_csv(mesh/name,float_precision="round_trip") for name in ("Joint_coordinate_FEM.csv","Member.csv","Link.csv")]
        meta=json.loads((mesh/"geometry.json").read_text())
        assert meta["k"]==k and meta["point_kN"]==1 and j.loc[j.working_load_kN.ne(0),"Joint_ID"].tolist()==["J1069"]
        idx=pd.Index(j.Joint_ID)
        solution=bridge.solve(j,m,l,app.CASE)
        closure=abs(solution["loads"][:,2].sum()+solution["reactions"][:,2].sum())
        assert closure<1e-5
        movements=solution["u"][:,[0,2,4]]
        observed=observations(j,solution)
        raw=app.forward_input.make_graph(app.forward_graph,j,m,l,f"k{k:02d}")
        inv=app.inverse_data.build_layout(j,m,l,observed,app.CASE,f"k{k:02d}",use_D=False)
        fmask=app.forward_input.prediction_mask(j.Connection_Type,app.forward_graph.DROP_RULES)
        phys=app.forward_equilibrium.build_physics(m,l,j,raw.conn_type,app.forward_graph.DROP_RULES)
        f=dict(joint_ids=idx.to_numpy(dtype=str),xyz=j[["X","Y","Z"]].to_numpy(float),
               member_ids=m.Member_ID.to_numpy(dtype=str),link_ids=l.Link_ID.to_numpy(dtype=str),
               member_type=m.Member_Type.to_numpy(dtype=str),member_span=m.Segment_Column.to_numpy(),
               self_weight=j.self_weight_kN.to_numpy(),working_load=j.working_load_kN.to_numpy(),
               joint_type=j.Connection_Type.to_numpy(dtype=str),link_type=l.Link_Type.to_numpy(dtype=str),
               member_level=m.Segment_Level.to_numpy(),fem_motion_6=solution["u"],fem_reaction=solution["reactions"],
               fem_motion=movements,fem_applied=solution["loads"],restraints=solution["restraints"],
               fem_beam=physical_beams(m),fem_link=l[list(app.LINK_TARGET_COLUMNS)].to_numpy(float),
               fem_force=solution["loads"][:,[0,2]]+solution["reactions"][:,[0,2]],eq_group=inv.group_id.numpy(),
               beam_ends=np.column_stack([idx.get_indexer(m[col]) for col in ("Start_Joint_ID","End_Joint_ID")]),
               link_ends=np.column_stack([idx.get_indexer(l[col]) for col in ("Original_Joint_ID","Offset_Joint_ID")]),
               forward_mask=fmask,beam_mask=inv.beam_mask.numpy(),link_mask=inv.link_mask.numpy(),
               force_mask=inv.force_mask.numpy(),native_joint=np.isin(idx,native))
        assert f["native_joint"].sum()==len(native)
        np.testing.assert_array_equal(inv.joint_id,idx)
        with torch.inference_mode():
            for name,mid in app.MODELS.items():
                ck,network=net["forward"][name];norm=ck["norm"]
                g=app.forward_input.normalise_graph(raw,norm,app.forward_graph)
                direct=(network(g)*norm["ysd"]+norm["ymu"]).double().numpy()/1000.
                scales=app.forward_equilibrium.phys_scale(phys,len(j),norm["ysd"].numpy().astype(float)/1000.)
                rows=app.forward_equilibrium.residuals(phys,direct,scales)
                rho=np.full((len(j),3),np.nan)
                for c,key in enumerate(("Fx","Fz","My")):rho[phys[key]["ok"],c]=rows[key]["norm"]
                f["forward_direct_"+mid]=direct
                f["forward_motion_"+mid]=app.forward_input.reconstruct(direct,j,l,app.forward_graph.DROP_RULES)[0]
                f["forward_rho_"+mid]=rho
                f["forward_scale"]=np.column_stack([scales[key] for key in ("Fx","Fz","My")])
                ck,network=net["inverse"][name];norm=ck["norm"]
                g=app.inverse_data.normalise(inv.clone(),norm)
                pred=network(SimpleNamespace(**{key:getattr(g,key) for key in app.NET_FIELDS}))
                beam=app.inverse_physics.masked_exp(app.inverse_data.denorm_beam(pred["beam"],norm),g.beam_mask)
                link=app.inverse_physics.masked_exp(app.inverse_data.denorm_link(pred["link"],g.link_type_id,norm),g.link_mask)
                force=app.inverse_data.denorm_force(pred["force"],norm)
                assert not g.has_horizontal
                force[:,0]=torch.where(g.restraint[:,0]>.5,force[:,0],0.)
                res=app.inverse_physics.equilibrium_rows(g,beam[:,0],beam[:,1],link,force)
                rho=np.where(res["row_valid"].numpy(),res["rho"].numpy(),np.nan)
                ng=res["n_groups"]
                f["inverse_node_rho_"+mid]=rho[ng:]
                f["inverse_group_rho_"+mid]=rho[:ng]
                beam,link,force=beam.numpy(),link.numpy(),force.numpy()
                f["inverse_beam_"+mid]=beam;f["inverse_link_"+mid]=link;f["inverse_force_"+mid]=force
                u,residual=reconstruction(bridge,j,m,l,g,solution,beam,link,force)
                f["inverse_motion_"+mid]=u[:,[0,2,4]];f["inverse_motion_6_"+mid]=u
                timings.append(dict(k=k,model=name,relative_solve_residual=residual,
                                    reference_vertical_load_closure_kN=closure))
        np.savez_compressed(out/f"fields_k{k:02d}.npz",**f)
        print(f"k={k}: 10 network evaluations and 5 return solves",flush=True)
    pd.DataFrame(timings).to_csv(out/"replay_fem_checks.csv",index=False)


def quality(out,quality_limits):
    cols=["k","task","model","span"]
    ref=pd.read_csv(STUDY/"data/ledger_metrics.csv",dtype={"span":str}).set_index(cols).sort_index()
    replay=pd.read_csv(out/"ledger_metrics.csv",dtype={"span":str}).set_index(cols).sort_index()
    assert len(ref)==1000 and ref.index.equals(replay.index)
    for key in ("mesh_joints","eq_count_Fx","eq_count_Fz","eq_count_My"):
        np.testing.assert_array_equal(ref[key],replay[key])
    metrics={}
    for key,tol in quality_limits.items():
        valid=ref[key].notna()
        np.testing.assert_array_equal(valid,replay[key].notna())
        delta=(replay[key]-ref[key]).abs()
        metrics[key]=float(delta[valid].max())
        np.testing.assert_allclose(replay.loc[valid,key],ref.loc[valid,key],rtol=0,atol=tol,err_msg=key)
    for (_, _),block in ref.reset_index().query("span=='all'").groupby(["k","task"]):
        level=block.k.iloc[0];task=block.task.iloc[0]
        same=replay.reset_index().query("span=='all' and k==@level and task==@task")
        for key in ["nrmse_pct","eq_loss"]+(["ei_relative_rms_pct"] if task=="inverse" else []):
            assert block.loc[block[key].idxmin(),"model"]==same.loc[same[key].idxmin(),"model"],(level,task,key)
    print("Maximum absolute change in regional scores",metrics,flush=True)
    (out/"comparison_with_archive.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--supplement",type=Path,help="portable supplement root, automatically located in the release")
    cli.add_argument("--geometry",type=Path,default=STUDY/"geometry",help="controlled mesh directory")
    cli.add_argument("--output",type=Path,default=Path("replayed/data"))
    cli.add_argument("--from-archive",action="store_true",help="recalculate the scores from the saved fields without inference")
    a=cli.parse_args();out=a.output.resolve()
    if out==STUDY/"data":cli.error("Choose a separate output directory to preserve the archived results.")
    out.mkdir(parents=True,exist_ok=True)
    if a.from_archive:
        for k in range(10):shutil.copyfile(STUDY/"data"/f"fields_k{k:02d}.npz",out/f"fields_k{k:02d}.npz")
    else:
        fresh(supplementary(STUDY,a.supplement),a.geometry,out)
    aggregate.main(out,a.geometry)
    check_local_scores.validate(out,a.geometry)
    quality(out,dict(nrmse_pct=.04,nmae_pct=.04,eq_loss=.0002,ei_relative_rms_pct=.03))
