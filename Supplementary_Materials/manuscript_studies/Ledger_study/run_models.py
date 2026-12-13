"""FEM references, ten frozen networks and inverse return solves on the refined front ledger.

Run in the project PyTorch environment with --workspace v25 --output <directory>.
The ten fields_kNN.npz archives retain physical response arrays and the valid
checkpoint equilibrium rows, in x-force, z-force, y-moment column order.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
import numpy as np
import pandas as pd
import torch

MODELS = ("A1","A3","A4","A5","A7")
SPRINGS = ("KUx_kN_per_m","KUz_kN_per_m","KRy_kNm_per_rad")
EQ = ("Fx","Fz","My")
COMBO = "COMBO_SW_IL_WL"
CASE = "layout_0789_lc5"


def array(item):
    return item.detach().cpu().numpy()


def physical_beams(m):
    diameter = m.Diameter_mm.to_numpy(dtype=float)/1000.
    inside = diameter-2*m.Thickness_mm.to_numpy(dtype=float)/1000.
    modulus = 1000.*m.Elastic_Modulus_MPa.to_numpy(dtype=float)
    return np.column_stack((modulus*np.pi*(diameter**2-inside**2)/4.,
                            modulus*np.pi*(diameter**4-inside**4)/64.))


def initialize(work, out, edition):
    sys.path.insert(0, str(edition/"reproduce/evidence/paired_mesh"))
    import local_refinement as protocol
    project = work.parents[1]/"BSP_Files/Bamboo_Scaffolding_Project"
    manifest = json.loads((edition/"data/checkpoints.json").read_text(encoding="utf8"))
    assert len(manifest) == 10
    for row in manifest:
        file = project/"models/Final_Models"/row["inference_file"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == row["inference_sha256"]
    pd.DataFrame(manifest).to_csv(out/"checkpoints.csv",index=False)
    split = pd.read_csv(edition/"data/scaffold_case_splits.csv").set_index("layout")
    assert tuple(split.loc[CASE, ["forward_split","inverse_split"]]) == ("test","test")
    protocol.initialize(work)
    sc = protocol.mesh.sc
    assert tuple(sc.fw.ids) == MODELS and set(sc.inv.engines) == set(MODELS)
    from inverse_solver import FEMBridge
    bridge = FEMBridge(work/"BSP_Fem_Solver.py", nu=.35, kappa=.5)
    return sc, bridge


def reconstruction(bridge, j, m, links, d, base, beam, link, force):
    bm, lm = array(d.beam_mask), array(d.link_mask)
    assert np.array_equal(bm[:,0], bm[:,1])
    beam_overrides = {mid:tuple(b) for mid,b,mask in zip(d.member_id,beam,bm[:,0]) if mask}
    link_overrides = {lid:{SPRINGS[q]:v[q] for q in np.flatnonzero(mask)}
                      for lid,v,mask in zip(d.link_id,link,lm) if mask.any()}
    # S_z is applied plus reaction; only unconstrained vertical equations accept it as applied F_z.
    load = base["loads"].copy()
    free = ~base["restraints"][:,2].astype(bool)
    load[free,2] = force[free,1]
    args = dict(beam_overrides=beam_overrides, link_overrides=link_overrides,
                applied_load_overrides=dict(zip(d.joint_id,load)))
    result = bridge.solve(j,m,links,COMBO,**args)
    assert np.array_equal(result["loads"],load) and result["relative_residual"] < 1e-4
    return result["u"], float(result["relative_residual"])


def eq_mean(rho):
    # No equation for a component makes zero contribution in the inverse checkpoint loss.
    return sum(float(np.nanmean(q[np.isfinite(q)]**2)) for q in rho.T if np.isfinite(q).any())


def observations(j, base):
    u, r = base["u"], base["reactions"]
    return pd.DataFrame(dict(Joint_ID=j.Joint_ID, Load_Case=COMBO,
        Disp_U1_m=u[:,0], Disp_U3_m=u[:,2], Rot_R2_rad=u[:,4],
        React_F1_kN=r[:,0], React_F2_kN=r[:,1], React_F3_kN=r[:,2]))


def group_check(graph, definitions, info, task, k):
    node, hedge = array(graph.hyperedge_index)
    kind = array(graph.hyperedge_type)
    ids = np.asarray(graph.joint_id)
    spans = {str(span):frozenset(jids) for span,jids in info["span_joints"].items()}
    ledger = frozenset().union(*spans.values())
    records=[]
    for name,expected in [("bay_ledger",spans),("long_ledger",{"whole":ledger})]:
        candidates = {i:frozenset(ids[node[hedge==i]]) for i in np.flatnonzero(kind==definitions.TYPE_ID[name])}
        for bay,jids in expected.items():
            matches = [i for i,v in candidates.items() if v==jids]
            assert len(matches)==1,(k,task,bay,name,len(jids),[(i,len(v&jids)) for i,v in candidates.items()])
            records.append(dict(task=task,k=k,span=bay,relation=name,hyperedge=matches[0],joints=len(jids),
                                original_mesh_joints="|".join(sorted(jids))))
    return records


def one_state(sc, bridge, work, out, k, load_amount, variant):
    start = time.monotonic()
    j, m, links, info = variant(k)
    j = j.copy(deep=True)
    loaded = j.working_load_kN.ne(0)
    assert j.loc[loaded,"Joint_ID"].tolist() == ["J1069"]
    assert np.isclose(j.loc[loaded,"working_load_kN"].item(),1.)
    assert (j[["impact_load_kN","wind_load_kN"]].fillna(0.) == 0).all().all()
    j.loc[loaded,"working_load_kN"] = load_amount
    tag = f"front_ledger_0789_k{k:02d}_{load_amount:g}kN"
    suffix = f"k{k:02d}" + ("" if load_amount == 1 else f"_{load_amount:g}kN")
    idx = pd.Index(j.Joint_ID)
    base = bridge.solve(j,m,links,COMBO)
    # Cross-check the original solver against the project vectorized FEM assembly.
    u_fast,r_fast = sc.solve(j,m,links)
    u,r = base["u"],base["reactions"]
    np.testing.assert_allclose(u,u_fast,rtol=4e-5,atol=1e-7)
    np.testing.assert_allclose(r,r_fast,rtol=5e-5,atol=4e-5)
    assert base["relative_residual"] < 1e-4
    closure = abs(r[:,2].sum()+base["loads"][:,2].sum())
    assert closure < 1e-5
    motion = u[:,[0,2,4]]
    fw = sc.fw
    raw = fw.gi.make_graph(fw.defs,j,m,links,tag=tag)
    graph = fw.gi.normalise_graph(raw,fw.norm,fw.defs)
    batch = fw.Batch.from_data_list([graph])
    phys = fw.defs.build_physics(m,links,j.set_index("Joint_ID"),raw.conn_type)
    phys["scale"] = fw.defs.phys_scale(phys,len(j),fw.norm["ysd"]/1000.)
    fw.defs.PHYS = {tag:phys}
    forward_mask = torch.as_tensor(fw.gi.prediction_mask(j.Connection_Type,fw.MASK))
    forward_target = (torch.as_tensor(motion*1000.,dtype=torch.float64)-fw.norm["ymu"])/fw.norm["ysd"]
    inv = sc.inv
    d = inv.make_graph(j,m,links,observations(j,base),tag)
    assert list(d.joint_id)==list(idx) and list(d.member_id)==list(m.Member_ID) and list(d.link_id)==list(links.Link_ID)
    assert list(raw.joint_id) == list(idx)
    memberships = group_check(raw,fw.defs,info,"forward",k)+group_check(d,inv.ID,info,"inverse",k)
    pd.DataFrame(memberships).rename(columns={"original_mesh_joints":"joint_ids"}).to_csv(out/("groups_"+suffix+".csv"),index=False)
    led = idx.get_indexer(sorted(set().union(*info["span_joints"].values())))
    assert array(forward_mask)[led,1].all() and array(d.force_mask)[led,1].all()
    assert array(d.force_mask)[idx.get_loc("J1069"),1] and array(d.link_mask)[d.link_id.index("L29"),1] and not base["restraints"][idx.get_loc("J1069"),2]
    beam_ref = physical_beams(m)
    force_ref = base["loads"][:,[0,2]]+r[:,[0,2]]
    np.testing.assert_allclose(d.force_y.double().numpy(),force_ref,atol=2e-6)
    np.testing.assert_allclose(np.exp(d.beam_y.double().numpy()),beam_ref,rtol=1e-6)
    native = set(pd.read_csv(work.parent/"DATASET"/CASE/"Joint_coordinate_FEM.csv",usecols=["Joint_ID"]).Joint_ID)
    native_mask = np.array([jid in native for jid in idx])
    inv_input = SimpleNamespace(**{col:getattr(d,col) for col in inv.NET_FIELDS})
    data = dict(joint_ids=idx.to_numpy(dtype=str), xyz=j[["X","Y","Z"]].to_numpy(dtype=float),
        member_ids=m.Member_ID.to_numpy(dtype=str), link_ids=links.Link_ID.to_numpy(dtype=str),
        joint_type=j.Connection_Type.to_numpy(dtype=str), link_type=links.Link_Type.to_numpy(dtype=str),
        member_type=m.Member_Type.to_numpy(dtype=str), member_span=m.Segment_Column.to_numpy(),
        member_level=m.Segment_Level.to_numpy(), self_weight=j.self_weight_kN.to_numpy(),
        working_load=j.working_load_kN.to_numpy(), fem_applied=base["loads"], fem_reaction=r,
        fem_motion=motion, fem_motion_6=u, fem_beam=beam_ref, fem_force=force_ref,
        fem_link=links.loc[:,list(SPRINGS)].to_numpy(dtype=float), eq_group=array(d.group_id),
        beam_ends=np.column_stack([idx.get_indexer(m[c]) for c in ["Start_Joint_ID","End_Joint_ID"]]),
        link_ends=np.column_stack([idx.get_indexer(links[c]) for c in ["Original_Joint_ID","Offset_Joint_ID"]]),
        forward_mask=array(forward_mask), beam_mask=array(d.beam_mask), link_mask=array(d.link_mask),
        force_mask=array(d.force_mask), native_joint=native_mask, restraints=base["restraints"])
    assert (data["beam_ends"]>=0).all() and (data["link_ends"]>=0).all()
    assert data["native_joint"].sum()==len(native) and np.isfinite(motion).all()
    rows=[]
    with torch.inference_mode():
        for model in MODELS:
            pred = fw.models[model].network(graph).cpu()
            residuals = fw.defs.phys_residual(pred,batch,[tag])
            rho = np.full((len(j),3),np.nan)
            for q,name in enumerate(EQ):
                rho[array(phys[name]["ok"]),q] = array(residuals[name])
            e_forward = sum(float(residuals[name].square().mean()) for name in EQ)
            np.testing.assert_allclose(eq_mean(rho),e_forward,rtol=4e-7)
            si_scaled = array(pred*fw.norm["ysd"]+fw.norm["ymu"]).astype(float)
            data["forward_direct_"+model] = si_scaled/1000.
            data["forward_motion_"+model] = fw.gi.reconstruct(si_scaled,j,links,fw.MASK)[0]/1000.
            data["forward_rho_"+model] = rho
            data["forward_scale"] = np.column_stack([array(phys["scale"][name]) for name in EQ])
            rows.append(dict(k=k,load_kN=load_amount,model=model,task="forward",mse=sc.masked_mse(pred-forward_target,forward_mask),
                eq=e_forward,solve_residual=np.nan))

            engine = inv.engines[model]
            prediction = engine.net(inv_input)
            b = inv.PH.masked_exp(inv.ID.denorm_beam(prediction["beam"],engine.norm),d.beam_mask)
            l = inv.PH.masked_exp(inv.ID.denorm_link(prediction["link"],d.link_type_id,engine.norm),d.link_mask)
            f = inv.ID.denorm_force(prediction["force"],engine.norm)
            assert not d.has_horizontal
            f[:,0] = torch.where(d.restraint[:,0]>.5,f[:,0],0.)
            residual = inv.PH.equilibrium_rows(d,b[:,0],b[:,1],l,f)
            rho_i = np.where(array(residual["row_valid"]),array(residual["rho"]),np.nan)
            ng = int(residual["n_groups"])
            assert (array(residual["row_kind"])[:ng]==0).all() and (array(residual["row_kind"])[ng:]==1).all()
            np.testing.assert_array_equal(array(residual["row_owner"])[ng:],np.arange(len(j)))
            np.testing.assert_array_equal(array(residual["row_owner"])[:ng],np.arange(ng))
            e_inverse = float(inv.PH.physics_loss(residual)[0])
            np.testing.assert_allclose(eq_mean(rho_i),e_inverse,rtol=2e-14,atol=1e-17)
            data["inverse_node_rho_"+model] = rho_i[ng:]
            data["inverse_group_rho_"+model] = rho_i[:ng]
            data["inverse_beam_"+model],data["inverse_link_"+model],data["inverse_force_"+model] = array(b),array(l),array(f)
            reconstructed,solve_residual = reconstruction(bridge,j,m,links,d,base,array(b),array(l),array(f))
            data["inverse_motion_"+model] = reconstructed[:,[0,2,4]]
            data["inverse_motion_6_"+model] = reconstructed
            inv_mse=sum(sc.masked_mse(prediction[t]-getattr(d,t+"_yn"),getattr(d,t+"_mask")) for t in ("beam","link","force"))/3.
            rows.append(dict(k=k,load_kN=load_amount,model=model,task="inverse",mse=inv_mse,
                eq=e_inverse,solve_residual=solve_residual))
    # Reference comparison repeats the frozen trainers' aggregation for all channels.
    historical = sc.evaluate(j,m,links,tag+"_check",response=(u,r))["scores"]
    values = {(item["task"],item["model"][-1]):item for item in historical}
    for row in rows:
        wanted=values[row["task"],row["model"][-1]]
        np.testing.assert_allclose([row["mse"],row["eq"]],[wanted["mse"],wanted["eq"]],rtol=2e-6,atol=1e-8)
        row.update(fem_force_closure_kN=closure,fem_fast_max_uz_mm=float(np.max(abs(u[:,2]-u_fast[:,2]))*1000.))
    assert all(v.dtype!=object for v in data.values()), [k for k,v in data.items() if v.dtype==object]
    np.savez_compressed(out/("fields_"+suffix+".npz"),**data)
    pd.DataFrame(rows).to_csv(out/("scores_"+suffix+".csv"),index=False)
    print(f"{tag}: checked 10 networks and 5 reconstructed FEM solutions in {time.monotonic()-start:.1f}s",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--edition",type=Path,help="Existing edition containing the five-model inference drivers")
    parser.add_argument("--levels",type=int,nargs="+",default=list(range(10)))
    parser.add_argument("--working-kN",type=float,default=1.)
    parser.add_argument("--native-graphs",action="store_true",help="Use original preprocessing for independent replay")
    args=parser.parse_args()
    if args.native_graphs:
        os.environ["BSP_SLOW_GRAPHS"]="1"
    work=args.workspace.resolve(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    edition=args.edition.resolve() if args.edition else work/"tmp/dec04_next/source"
    sc,bridge=initialize(work,out,edition)
    from mesh_ledger import variant
    for level in args.levels:
        assert 0 <= level <= 9 and args.working_kN>0
        one_state(sc,bridge,work,out,level,args.working_kN,variant)
