"""Reconstruct the finest ledger with one local prediction changed at a time."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def compare(study, workspace=None, supplement=None, data=None):
    if workspace is not None:
        gui = workspace.parents[1] / "BSP_Files/Bamboo_Scaffolding_Project/gui/python"
        solver = workspace / "BSP_Fem_Solver.py"
    else:
        from portable_paths import supplementary
        gui = supplementary(study,supplement) / "code"
        solver = gui / "fem_solver.py"
    data = study / "data" if data is None else Path(data)
    sys.path.insert(0, str(gui))
    from inverse_solver import FEMBridge, LINK_TARGET_COLUMNS

    bridge = FEMBridge(solver, nu=.35, kappa=.5)
    mesh = study / "geometry/meshes/k09"
    joints, members, links = [pd.read_csv(mesh / name) for name in
                              ("Joint_coordinate_FEM.csv", "Member.csv", "Link.csv")]
    with np.load(data / "fields_k09.npz") as archive:
        fields = dict(archive)
    for ids, saved_ids in ((joints.Joint_ID, "joint_ids"), (members.Member_ID, "member_ids"),
                           (links.Link_ID, "link_ids")):
        np.testing.assert_array_equal(ids.to_numpy(), fields[saved_ids])
    ledger = fields["member_type"] == "Ledger_F5"
    nodes = np.unique(fields["beam_ends"][ledger])
    loaded = list(joints.Joint_ID).index("J1069")
    ledger_site = list(joints.Joint_ID).index("J497")
    lashing = list(links.Link_ID).index("L29")
    assert len(nodes) == 122 and loaded not in nodes and ledger_site in nodes
    assert fields["force_mask"][loaded,1] and fields["working_load"][loaded] == 1.
    assert fields["eq_group"][loaded] == fields["eq_group"][ledger_site]
    assert tuple(fields["link_ends"][list(links.Link_ID).index("L371")]) == (ledger_site,loaded)
    free = ~fields["restraints"][:, 2].astype(bool)
    assert fields["link_mask"][lashing, 1] and free[loaded]
    uz_scale = json.loads((data / "normalization.json").read_text())["uz_range_mm"]
    records = []
    for model, donor in (("A4", "A5"), ("A5", "A4")):
        for spring, force in ((False, False), (True, False), (False, True), (True, True)):
            beams = {mid: tuple(values) for mid, values, mask in
                     zip(members.Member_ID, fields["inverse_beam_" + model], fields["beam_mask"])
                     if mask[0]}
            link_values = fields["inverse_link_" + model].copy()
            if spring:
                link_values[lashing, 1] = fields["inverse_link_" + donor][lashing, 1]
            springs = {lid: {LINK_TARGET_COLUMNS[q]: v[q] for q in np.flatnonzero(mask)}
                       for lid, v, mask in zip(links.Link_ID, link_values, fields["link_mask"])
                       if mask.any()}
            loads = fields["fem_applied"].copy()
            loads[free, 2] = fields["inverse_force_" + model][free, 1]
            if force:
                loads[loaded, 2] = fields["inverse_force_" + donor][loaded, 1]
            result = bridge.solve(joints, members, links, "COMBO_SW_IL_WL", beam_overrides=beams,
                                  link_overrides=springs, applied_load_overrides=dict(zip(joints.Joint_ID, loads)))
            assert result["relative_residual"] < 1e-5
            uz = result["u"][:, 2] * 1000
            if not spring and not force:
                np.testing.assert_allclose(uz, fields["inverse_motion_" + model][:, 1]*1000,
                                           rtol=1e-7, atol=2e-5)
            error = uz[nodes] - fields["fem_motion"][nodes, 1]*1000
            names = {"A4": "HH", "A5": "HHH"}
            records.append(dict(base_model=names[model], L29_Kz_from=names[donor if spring else model],
                                J1069_Sz_from=names[donor if force else model], ledger_joints=len(nodes),
                                ledger_uz_nrmse_pct=100*np.sqrt(np.mean(error**2))/uz_scale,
                                J497_uz_mm=uz[ledger_site], fem_J497_uz_mm=fields["fem_motion"][ledger_site,1]*1000,
                                J1069_uz_mm=uz[loaded], fem_J1069_uz_mm=fields["fem_motion"][loaded,1]*1000,
                                relative_solve_residual=result["relative_residual"]))
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", nargs="?", type=Path, help="optional original v25 directory (author environment)")
    parser.add_argument("--supplement", type=Path, help="folder containing the portable models and code")
    parser.add_argument("--data", type=Path, help="optional regenerated k09 field and normalization directory")
    parser.add_argument("--output", type=Path, default=Path("replayed/crossing_substitutions_k09.csv"))
    args = parser.parse_args()
    study = Path(__file__).resolve().parent
    table = compare(study, args.workspace.resolve() if args.workspace else None, args.supplement, args.data)
    reference = pd.read_csv(study/"data/crossing_substitutions_k09.csv")
    keys=["base_model","L29_Kz_from","J1069_Sz_from"]
    assert table[keys].equals(reference[keys])
    np.testing.assert_allclose(table.ledger_uz_nrmse_pct,reference.ledger_uz_nrmse_pct,atol=.02 if args.data else 1e-6,rtol=0)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    table.to_csv(args.output, index=False)
    print(table.to_string(index=False))
