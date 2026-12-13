"""Run the study checkpoints from scaffold CSVs and draw the resulting shapes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
import forward_architectures, forward_equilibrium, forward_graph, forward_input
import inverse_architectures, inverse_data, inverse_physics
from inverse_solver import FEMBridge, LINK_TARGET_COLUMNS
from plot_predictions import draw_properties, draw_shapes

MODELS = {"GNN": "A1", "H": "A3", "HH": "A4", "HHH": "A5", "HHH+Phy": "A7"}
CASE = "COMBO_SW_IL_WL"
DOFS = ("Ux", "Uz", "Ry")
COLS = ("Disp_U1_m", "Disp_U3_m", "Rot_R2_rad")
NET_FIELDS = ("x", "hyperedge_attr", "hyperedge_type", "hyperedge_has_attr", "hyperedge_index",
              "edge_index", "edge_hedge", "beam_end", "beam_hedge", "link_end", "link_hedge")


def checkpoint(task, model, records):
    row = next(r for r in records if r["task"] == task and r["label"].replace("'", "") == "M"+MODELS[model][1:])
    path = ROOT / "models" / row["inference_file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["inference_sha256"]:
        raise ValueError(f"Unexpected checkpoint hash for {task} {model}")
    # Load only the original bundled files after checking their recorded SHA-256.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["task_kind"] != task or ck["model_id"] != MODELS[model] or ck["split_fp"] != row["split_fingerprint"]:
        raise ValueError(f"Checkpoint metadata mismatch for {task} {model}")
    constructor = forward_architectures.build_model if task == "forward" else inverse_architectures.build_inverse_model
    net = constructor(ck["config"])
    net.load_state_dict(ck["state_dict"], strict=True)
    return ck, net.eval()


def read_observations(file, joints):
    table = pd.read_csv(file)
    if "Load_Case" in table:
        table = table.loc[table.Load_Case == CASE].copy()
    else:
        table["Load_Case"] = CASE
    table = table.set_index("Joint_ID", verify_integrity=True).loc[joints.Joint_ID].reset_index()
    if not np.isfinite(table[list(COLS)].to_numpy()).all():
        raise ValueError("Inverse prediction requires three finite observed movements at every joint.")
    # The original preprocessing also constructs training labels. Reaction placeholders are label-only.
    for col in ("React_F1_kN", "React_F2_kN", "React_F3_kN"):
        if col not in table:
            table[col] = 0.0
    return table


def motion_scores(table, model, kind, y, yhat, masks, ranges):
    for k, target in enumerate(DOFS):
        add_score(table, model, kind, target, 1000*y[:, k], 1000*yhat[:, k], masks[:, k],
                  ranges.loc["forward", target])


def add_score(table, model, kind, quantity, y, yhat, mask, stats):
    if mask.any():
        error = (np.asarray(yhat, dtype=float) - y)[mask]
        if not np.isfinite(error).all():
            raise ValueError(f"Non-finite eligible {quantity} output in {model}")
        rmse = float(np.sqrt(np.mean(error**2)))
        table.append(dict(model=model, task=kind, quantity=quantity, n=int(mask.sum()), unit=stats.unit,
                          RMSE=rmse, NRMSE_percent=100*rmse/(stats.FEM_max-stats.FEM_min)))


def motion_table(ids, model, ref, output, mask, direct=None):
    table = pd.DataFrame(dict(Joint_ID=ids, model=model))
    for k,(dof,unit) in enumerate(zip(DOFS,("mm","mm","mrad"))):
        table[f"{dof}_model_{unit}"] = output[:, k]*1000
        if ref is not None:
            table[f"{dof}_FEM_{unit}"] = ref[:, k]*1000
        table[f"{dof}_scored"] = mask[:, k]
        if direct is not None:
            table[f"{dof}_network_{unit}"] = np.where(mask[:, k], 1000*direct[:,k], np.nan)
    return table


def parameter_table(ids, id_col, model, names, units, truth, pred, mask):
    df=pd.DataFrame({id_col:ids, "model":model})
    for k,(name,unit) in enumerate(zip(names,units)):
        df[f"{name}_model_{unit}"]=np.where(mask[:,k],pred[:,k],np.nan)
        df[f"{name}_ref_{unit}"]=np.where(mask[:,k],truth[:,k],np.nan)
        df[f"{name}_scored"]=mask[:,k]
    return df


def predict(args):
    layout=args.layout.resolve()
    output=args.output.resolve()
    if output == layout or output in layout.parents or output == ROOT or output.is_relative_to(ROOT/"models"):
        raise ValueError("Choose a separate results directory.")
    output.mkdir(parents=True,exist_ok=True)
    joints, members, links = [pd.read_csv(layout/f) for f in ("Joint_coordinate_FEM.csv","Member.csv","Link.csv")]
    records=json.loads((ROOT/"models/checkpoints.json").read_text(encoding="utf8"))
    ranges=pd.read_csv(ROOT/"models/test_ranges.csv").set_index(["task","target"])
    bridge=FEMBridge(ROOT/"code/fem_solver.py", nu=.35,kappa=.5)
    fem=None if args.skip_reference else bridge.solve(joints,members,links,CASE)
    ref=None if fem is None else fem["u"][:,[0,2,4]]
    ids=joints.Joint_ID.to_numpy()
    if fem is not None:
        np.testing.assert_array_equal(ids,fem["joint_ids"])
        net_truth=fem["loads"][:,[0,2]] + fem["reactions"][:,[0,2]]
    tasks=("forward","inverse") if args.task=="both" else (args.task,)
    fp=forward_input.prediction_mask(joints.Connection_Type,forward_graph.DROP_RULES)
    if "forward" in tasks:
        raw=forward_input.make_graph(forward_graph,joints,members,links,tag=layout.name)
        physics=forward_equilibrium.build_physics(members,links,joints,raw.conn_type,forward_graph.DROP_RULES)
    if "inverse" in tasks:
        obs=read_observations(args.observations or layout/"Joint_results_FEM.csv",joints)
        base=inverse_data.build_layout(joints,members,links,obs,CASE,layout.name,use_D=False)
        for seq,wanted in ((base.joint_id,ids),(base.link_id,links.Link_ID),(base.member_id,members.Member_ID)):
            np.testing.assert_array_equal(seq,wanted)
        if base.has_horizontal:
            raise ValueError("The published load combination has vertical external loads only.")
    scores=[];eqs=[]
    result={}; shapes={task:{} for task in tasks}
    def collect(file, table):
        result.setdefault(file,[]).append(table)
    for model in args.models:
        for task in tasks:
            print(layout.name,task,model,flush=True)
            ck,net=checkpoint(task,model,records); norm=ck["norm"]
            if task=="forward":
                if (ck["schema"]!=forward_graph.SCHEMA_ID or ck["drop_rules"]!=forward_graph.DROP_RULES
                        or list(ck["node_feats"])!=forward_graph.NODE_FEATS or list(ck["edge_types"])!=forward_graph.EDGE_TYPES):
                    raise ValueError("Forward checkpoint and graph schema disagree.")
                graph=forward_input.normalise_graph(raw,norm,forward_graph)
                pred=net.to(args.device)(graph.to(args.device)).cpu()
                direct=((pred*norm["ysd"]+norm["ymu"]).numpy()/1000.).astype(float)
                shown=forward_input.reconstruct(direct,joints,links,ck["drop_rules"])[0]
                shapes[task][model]=shown
                collect("forward_nodes",motion_table(ids,model,ref,shown,fp,direct))
                if ref is not None:
                    motion_scores(scores,model,task,ref,direct,fp,ranges)
                scales=forward_equilibrium.phys_scale(physics,len(joints),norm["ysd"].numpy().astype(float)/1000.)
                rows=forward_equilibrium.residuals(physics,direct,scales)
                eq=sum(float(np.mean(rows[name]["norm"]**2)) for name in ("Fx","Fz","My") if len(rows[name]["norm"]))
                eqs.append(dict(model=model,task=task,normalized_equilibrium=eq))
                continue
            if ck["schema"]!=inverse_data.SCHEMA_ID or ck["use_D"]:
                raise ValueError("Inverse checkpoint and graph schema disagree.")
            data=inverse_data.normalise(base.clone(),norm)
            # The network receives geometry, measured movements and connectivity. Labels stay off its input.
            inputs=SimpleNamespace(**{key:getattr(data,key).to(args.device) for key in NET_FIELDS})
            vals={key:t.cpu() for key,t in net.to(args.device)(inputs).items()}
            beam=inverse_physics.masked_exp(inverse_data.denorm_beam(vals["beam"],norm),base.beam_mask)
            link=inverse_physics.masked_exp(inverse_data.denorm_link(vals["link"],base.link_type_id,norm),base.link_mask)
            force=inverse_data.denorm_force(vals["force"],norm)
            force[:,0]=torch.where(base.restraint[:,0]>.5,force[:,0],0.)
            balance=inverse_physics.equilibrium_rows(data,beam[:,0],beam[:,1],link,force)
            eqs.append(dict(model=model,task=task,normalized_equilibrium=float(inverse_physics.physics_loss(balance)[0])))
            beam,link,force=beam.numpy(),link.numpy(),force.numpy()
            bm,lm,fm=base.beam_mask.numpy(),base.link_mask.numpy(),base.force_mask.numpy()
            btruth=np.exp(base.beam_y.double().numpy()); ltruth=links[list(LINK_TARGET_COLUMNS)].to_numpy(float)
            beam_map={mid:tuple(v) for mid,v,m in zip(base.member_id,beam,bm) if m[0]}
            link_map={lid:{LINK_TARGET_COLUMNS[q]:v[q] for q in np.flatnonzero(m)} for lid,v,m in zip(base.link_id,link,lm) if m.any()}
            fload=fem["loads"].copy();free=~fem["restraints"][:,2].astype(bool)
            fload[free,2]=force[free,1]
            solved=bridge.solve(joints,members,links,CASE,beam_overrides=beam_map,link_overrides=link_map,
                                applied_load_overrides=dict(zip(ids,fload)))
            if solved["relative_residual"]>=1e-4:raise ValueError("Inverse FEM solve did not converge.")
            shown=solved["u"][:,[0,2,4]];shapes[task][model]=shown
            collect("inverse_reconstructed_nodes",motion_table(ids,model,ref,shown,fp))
            motion_scores(scores,model,"inverse reconstruction",ref,shown,fp,ranges)
            for file,column,keys,units,jids,truth,pred,mask in [
                ("inverse_members","Member_ID",("EA","EI"),("kN","kNm2"),base.member_id,btruth,beam,bm),
                ("inverse_lashings","Link_ID",("KUx","KUz","KRy"),("kN_per_m","kN_per_m","kNm_per_rad"),base.link_id,ltruth,link,lm),
                ("inverse_forces","Joint_ID",("Sx","Sz"),("kN","kN"),ids,net_truth,force,fm)]:
                tab=parameter_table(jids,column,model,keys,units,truth,pred,mask)
                if file=="inverse_forces":
                    gravity=-joints.self_weight_kN.fillna(0).to_numpy(float)
                    tab["free_z"]=free
                    tab["pred_live_z_kN"]=np.where(free,force[:,1]-gravity,np.nan)
                    tab["ref_live_z_kN"]=np.where(free,fem["loads"][:,2]-gravity,np.nan)
                    tab["pred_reaction_z_kN"]=np.where(~free,force[:,1]-fem["loads"][:,2],np.nan)
                    tab["ref_reaction_z_kN"]=np.where(~free,fem["reactions"][:,2],np.nan)
                    rest_x=fem["restraints"][:,0].astype(bool)
                    tab["pred_reaction_x_kN"]=np.where(rest_x,force[:,0]-fem["loads"][:,0],np.nan)
                    tab["ref_reaction_x_kN"]=np.where(rest_x,fem["reactions"][:,0],np.nan)
                collect(file,tab)
                for q,t in enumerate(keys):
                    unit_scale=.001 if t=="EA" else 1.
                    add_score(scores,model,"inverse identification",t,truth[:,q]*unit_scale,pred[:,q]*unit_scale,mask[:,q],
                              ranges.loc["inverse",t])
    for file,tables in result.items():
        pd.concat(tables,ignore_index=True).to_csv(output/(file+".csv"),index=False)
    if scores:
        pd.DataFrame(scores).to_csv(output/"accuracy.csv",index=False)
    pd.DataFrame(eqs).to_csv(output/"equilibrium.csv",index=False)
    if ref is not None:
        pd.DataFrame(dict(Joint_ID=ids,Ux_m=ref[:,0],Uz_m=ref[:,1],Ry_rad=ref[:,2])).to_csv(output/"fem_reference.csv",index=False)
    if not args.no_plots:
        for task,fields in shapes.items():
            draw_shapes(joints,members,ref,fields,task,args.deformation,layout.name,output)
        if "inverse" in tasks:
            draw_properties(output,layout.name,args.models)
    print(f"Wrote {output}")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--layout",type=Path,default=ROOT/"examples/layout_0496_lc3",help="native scaffold CSV directory")
    cli.add_argument("--task",choices=("both","forward","inverse"),default="both")
    cli.add_argument("--models",nargs="+",default=["all"],help="all, or space-separated GNN H HH HHH HHH+Phy")
    cli.add_argument("--output",type=Path,default=Path("results"))
    cli.add_argument("--observations",type=Path,help="optional dense movements in the archived CSV units")
    cli.add_argument("--deformation",type=float,default=20.,help="drawing magnification")
    cli.add_argument("--no-plots",action="store_true")
    cli.add_argument("--skip-reference",action="store_true",help="forward prediction without a reference FEM solve")
    cli.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=cli.parse_args()
    if args.models==["all"]:args.models=list(MODELS)
    if not args.models or any(name not in MODELS for name in args.models) or len(set(args.models))!=len(args.models):
        cli.error("--models accepts all or a list of distinct model names")
    if not np.isfinite(args.deformation) or args.deformation<=0:cli.error("--deformation must be finite and positive")
    if args.device=="cuda" and not torch.cuda.is_available():cli.error("CUDA is unavailable. Use --device cpu.")
    if args.skip_reference and args.task!="forward":cli.error("--skip-reference is supported with --task forward")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high" if args.device=="cuda" else "highest")
    with torch.inference_mode(): predict(args)


if __name__=="__main__": main()
