"""Audit the controlled reference used for the lashing figures.

Run from the solver workspace. The two numerical records may be written to a
separate output folder with --out. The drawing sources are the MATLAB and
Illustrator scripts supplied in the same reproduction directory.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CASE = "layout_0789_lc5"
COMBO = "COMBO_SW_IL_WL"
JOINTS = ["J77", "J497", "J1069"]
DISP = ["Disp_U1_m", "Disp_U2_m", "Disp_U3_m", "Rot_R1_rad", "Rot_R2_rad", "Rot_R3_rad"]
REACT = ["React_F1_kN", "React_F2_kN", "React_F3_kN", "React_M1_kNm",
         "React_M2_kNm", "React_M3_kNm"]
def audit(workspace, out, reference):
    sys.path.insert(0, str(workspace))
    if (workspace / "fem_solver.py").is_file():
        import fem_solver as fem
    else:
        import BSP_Fem_Solver as fem
    root = reference
    j = pd.read_csv(root / "Joint_coordinate_FEM.csv").set_index("Joint_ID", drop=False)
    m = pd.read_csv(root / "Member.csv").set_index("Member_ID", drop=False)
    l = pd.read_csv(root / "Link.csv").set_index("Link_ID", drop=False)
    p = pd.read_csv(root / "Panel.csv")
    q = pd.read_csv(root / "Joint_results_FEM.csv",float_precision="round_trip", usecols=["Joint_ID", "Load_Case", *DISP, *REACT]).query("Load_Case == @COMBO").set_index("Joint_ID").loc[j.index]
    e = pd.read_csv(root / "Member_results_FEM.csv").query("Load_Case == @COMBO").set_index("Member_ID")
    solver = fem.ScaffoldFEM(j, m, l)
    solver.solve()
    saved = q[DISP].to_numpy().ravel()
    replay = solver.U[COMBO]
    replay_error = np.max(np.abs(saved.reshape(-1, 6) - replay.reshape(-1, 6)), axis=0)
    if np.max(replay_error) > 2e-6:
        raise ValueError(f"Reference solve differs from saved solution by {replay_error}.")

    xyz = j[["X", "Y", "Z"]]
    # The dataset generator calculated weights using its API geometry before
    # collocating lashing joints for the FEM. Audit the archived nodal weights
    # with those original member lengths, the recorded section and unit weight.
    generator_xyz=pd.read_csv(root / "Joint_coordinate_API.csv").set_index("Joint_ID")[["X","Y","Z"]]
    L=np.linalg.norm(generator_xyz.loc[m.End_Joint_ID].to_numpy()
                     - generator_xyz.loc[m.Start_Joint_ID].to_numpy(),axis=1)
    area=np.pi/4*((m.Diameter_mm/1000)**2-((m.Diameter_mm-2*m.Thickness_mm)/1000)**2)
    half_weight=(.5*area*m.Density_kN_per_m3*L).to_numpy()
    rebuilt_weight=pd.concat([pd.Series(half_weight,index=m.Start_Joint_ID),
                              pd.Series(half_weight,index=m.End_Joint_ID)])
    rebuilt_weight=rebuilt_weight.groupby(level=0).sum().reindex(j.index,fill_value=0.)
    weight_rounding=float((rebuilt_weight - j.self_weight_kN).abs().max())
    assert weight_rounding <= .500001e-6
    panels_load = pd.Series(0., index=j.index)
    for row in p.itertuples():
        ids = [getattr(row, f"Joint_{i}_ID") for i in range(1, 5)]
        vertices = xyz.loc[ids].to_numpy()
        area = np.linalg.norm(np.cross(vertices[1] - vertices[0], vertices[3] - vertices[0]))
        assert np.isclose(area, np.ptp(vertices[:, 0]) * row.Width_m)
        assert vertices[:, 2].max() == vertices[:, 2].min() < xyz.Z.max()
        assert j.loc[ids].Connection_Type.str.contains("transom").all()
        panels_load.loc[ids] += area * row.Loading_kN_per_m2 / 4
    point_work = j.working_load_kN - panels_load
    assert not p.Loading_kN_per_m2.ne(0).any()
    assert point_work[point_work>0].to_dict()=={"J1069":1.0}
    assert j.impact_load_kN.eq(0).all() and j.wind_load_kN.eq(0).all()
    assert point_work.min() >= -2e-6
    loads = []
    for kind, series in [("Working", point_work), ("Impact", j.impact_load_kN)]:
        for jid, value in series[series > 2e-6].items():
            assert "offset" in j.loc[jid].Connection_Type and j.loc[jid].Z < j.Z.max()
            loads.append(dict(kind=kind, joint=jid, kN=float(value)))
    spring = l.loc["L29"]
    assert [spring.Original_Joint_ID, spring.Offset_Joint_ID] == JOINTS[:2]
    assert l.loc["L371", ["Original_Joint_ID","Offset_Joint_ID"]].tolist()==JOINTS[1:]
    assert j.loc["J1069","Connection_Type"]=="transom-ledger-offset"
    details = {}
    signed = []
    end_check = []
    for ji, jid in enumerate(JOINTS):
        incident = m[(m.Start_Joint_ID == jid) | (m.End_Joint_ID == jid)]
        lst = l[(l.Original_Joint_ID == jid) | (l.Offset_Joint_ID == jid)]
        assert len(incident) == (2,2,1)[ji] and set(lst.index) == ({"L29"},{"L29","L371"},{"L371"})[ji]
        assert not solver.restraints()[solver.dofs_of(jid)].any()
        actions = {}
        arm_ids = {}
        for b in incident.itertuples():
            i_end = b.Start_Joint_ID == jid
            neighbour = b.End_Joint_ID if i_end else b.Start_Joint_ID
            delta = xyz.loc[neighbour] - xyz.loc[jid]
            if ji == 0:
                assert b.Member_Type.startswith("Standard") and abs(delta.Z) > 0
                arm = "Above" if delta.Z > 0 else "Below"
            elif ji == 1:
                assert b.Member_Type.startswith("Ledger") and abs(delta.X) > 0
                arm = "Right" if delta.X > 0 else "Left"
            else:
                assert b.Member_Type == "Transom" and abs(delta.Y)>0
                arm = "Transom beam"
            c = solver.member_cache[b.Member_ID]
            indices = solver.dofs_of(c["j1"]) + solver.dofs_of(c["j2"])
            local = c["Kl"] @ (c["T"] @ saved[indices])
            loc_end = local[:6] if i_end else local[6:]
            suffix = "Start" if i_end else "End"
            keys = [f"{col}_{suffix}_{unit}" for col, unit in
                    zip(["Axial", "Shear_V2", "Shear_V3", "Torsion", "Moment_M2", "Moment_M3"],
                        ["kN"] * 3 + ["kNm"] * 3)]
            archived = e.loc[b.Member_ID, keys].to_numpy(float)
            end_check.append(np.max(np.abs(((-1 if i_end else 1) * loc_end) - archived)))
            actions[arm] = c["R"].T @ loc_end[:3]
            actions[arm] = np.r_[actions[arm], c["R"].T @ loc_end[3:]]
            arm_ids[arm] = b.Member_ID
        if ji == 2:
            # The transom end is the loaded joint. The action at the ledger
            # from L371 must be equal and opposite to the action here.
            transom = l.loc["L371"]
            vector=transom[fem.LINK_DOF_COLS].to_numpy(float)
            k = np.where(vector>0,vector,fem.LINK_PENALTY)
            actions["L371"] = k * (q.loc[jid,DISP].to_numpy(float) - q.loc["J497",DISP].to_numpy(float))
        else:
            vector = spring[fem.LINK_DOF_COLS].to_numpy(float)
            k = np.where(vector > 0, vector, fem.LINK_PENALTY)
            actions["Lashing"] = k * (q.loc[jid, DISP].to_numpy(float) -
                                       q.loc[JOINTS[1 - ji], DISP].to_numpy(float))
            extra_link = lst.loc["L371"] if ji==1 else None
            if extra_link is None:
                actions["Transom"] = np.zeros(6)
            else:
                other = extra_link.Offset_Joint_ID if extra_link.Original_Joint_ID == jid else extra_link.Original_Joint_ID
                assert other == "J1069"
                stiffness = extra_link[fem.LINK_DOF_COLS].to_numpy(float)
                stiffness = np.where(stiffness > 0, stiffness, fem.LINK_PENALTY)
                actions["Transom"] = stiffness * (q.loc[jid, DISP].to_numpy(float) - q.loc[other, DISP].to_numpy(float))
        f = sum(factor * solver.load_vector(case)[solver.dofs_of(jid)]
                for case, factor in fem.COMBOS[COMBO].items())
        reaction = q.loc[jid, REACT].to_numpy(float)
        residual = sum(actions.values()) - f - reaction
        assert np.max(abs(residual[[0, 2, 4]])) < 1e-7 and np.max(abs(reaction)) == 0, (jid,residual,reaction)
        assert max(end_check) < 1e-8
        details[jid] = dict(arms=arm_ids, translation_m=q.loc[jid, DISP[:3]].to_list(),
                            rotation_rad=q.loc[jid, DISP[3:]].to_list(), residual=residual.tolist(),
                            applied=f.tolist(), reaction=reaction.tolist(),
                            nodal_self_weight_kN=float(j.loc[jid,"self_weight_kN"]),
                            nodal_working_load_kN=float(j.loc[jid,"working_load_kN"]))
        # A stiffness-matrix end action is exerted by the joint on the element.
        # For a free-body diagram of the JOINT, reverse all element and spring
        # actions. Applied loads and reactions retain their global sign.
        on_joint = {name: -value for name, value in actions.items()}
        on_joint.update({"Applied": f, "Reaction": reaction, "Residual": -residual})
        for name, component in on_joint.items():
            signed.append([jid, name, arm_ids.get(name, ""), *component])
    balance = pd.DataFrame(signed, columns=["joint", "source", "member", "Fx_kN", "Fy_kN",
                                           "Fz_kN", "Mx_kNm", "My_kNm", "Mz_kNm"])
    physical = balance.set_index(["joint","source"])
    keys=["Fx_kN","Fy_kN","Fz_kN","Mx_kNm","My_kNm","Mz_kNm"]
    np.testing.assert_allclose(physical.loc[("J497","Transom"),keys].to_numpy(float),
                               -physical.loc[("J1069","L371"),keys].to_numpy(float),atol=1e-12)
    balance.to_csv(out / "worked_joint_actions.csv", index=False)
    spring_ranges = {}
    for family,g in l.groupby("Link_Type"):
        spring_ranges[family] = {"count":len(g)}
        for col in fem.LINK_DOF_COLS:
            finite = g.loc[g[col] > 0, col]
            spring_ranges[family][col] = dict(min=float(finite.min()) if len(finite) else None,
                    max=float(finite.max()) if len(finite) else None, tied=int((g[col] < 0).sum()))
    most_down=q.Disp_U3_m.idxmin()
    summary = dict(layout=CASE, combo=COMBO, point_loads=loads, pressure_resultant_kN=panels_load.sum(),
                   self_weight_kN=j.self_weight_kN.sum(), self_weight_recomputed_kN=rebuilt_weight.sum(),
                   max_nodal_weight_rounding_kN=weight_rounding, loads_total_kN=j[["self_weight_kN",
                   "impact_load_kN", "working_load_kN"]].sum().sum(), joint_details=details, transom_link="L371", transom_joint="J1069",
                   dof_replay_max_abs=replay_error.tolist(), archive_local_end_max_abs=max(end_check),
                   property_ranges={name:[float(m[name].min()), float(m[name].max())] for name in
                       ["Elastic_Modulus_MPa", "Diameter_mm", "Thickness_mm"]},
                   max_displacement_m=float(np.linalg.norm(q[DISP[:3]], axis=1).max()),
                   maximum_downward_m=float(-q.loc[most_down, "Disp_U3_m"]), downward_joint=most_down,
                   selected_link="L29", selected_spring={col:float(spring[col]) for col in fem.LINK_DOF_COLS},
                   spring_ranges=spring_ranges,
                   reaction_Fz_total_kN=float(q.React_F3_kN.sum()))
    assert abs(summary["loads_total_kN"] - summary["reaction_Fz_total_kN"]) < 1e-5
    (out / "worked_case_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference",type=Path,required=True,help="Native point-load reference written by mesh_ledger.py and check_reference.py")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    audit(args.workspace.resolve(), args.out, args.reference)
