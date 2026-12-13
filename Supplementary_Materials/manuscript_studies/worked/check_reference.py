"""Independent native FEM solutions and point-load-only subdivision check for all ten meshes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace",type=Path)
    parser.add_argument("meshes",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0, str(args.workspace.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if (args.workspace / "fem_solver.py").is_file():
        import fem_solver as original
    else:
        import BSP_Fem_Solver as original
    from fast_fem import solve
    rows=[]
    prev=None
    combo="COMBO_SW_IL_WL"
    for k in range(10):
        path=args.meshes/f"k{k:02d}"
        j,m,l=[pd.read_csv(path/(name+".csv"),float_precision="round_trip") for name in ["Joint_coordinate_FEM","Member","Link"]]
        solver=original.ScaffoldFEM(j,m,l)
        solver.solve()
        u=solver.U[combo].reshape(-1,6)
        r=solver.Rreac[combo].reshape(-1,6)
        up=solver.U["WORKING_LOAD"].reshape(-1,6)
        uf,rf=solve(j,m,l)
        err=np.abs(u-uf).max(axis=0)
        np.testing.assert_allclose(uf,u,atol=1.4e-7,rtol=4e-5)
        assert abs(r[:,2].sum()-4.723613)<5e-6
        assert abs(rf[:,2].sum()-4.723613)<5e-6
        assert j.loc[j.working_load_kN>0,"Joint_ID"].tolist()==["J1069"]
        ids=j.set_index("Joint_ID")
        idx=ids.index.get_loc("J1069")
        if k==0:
            baseline=ids
            ref=up.copy()
            ref_all=u.copy()
            # Store only the combined movements and full signed end-action table
            # needed for the worked physical force and moment calculation.
            jr,mr=original.compute_results(solver)
            jr[jr.Load_Case.eq(combo)].to_csv(path/"Joint_results_FEM.csv",index=False)
            mr[mr.Load_Case.eq(combo)].to_csv(path/"Member_results_FEM.csv",index=False)
        ind=ids.index.get_indexer(baseline.index)
        dif=np.abs(up[ind]-ref)
        total_diff=abs(u[ind,2]-ref_all[:,2]).max()*1000
        if prev is not None:
            pd.testing.assert_frame_equal(ids.loc[prev.index,["X","Y","Z"]],prev[["X","Y","Z"]])
        prev=ids
        rows.append(dict(k=k,joints=len(j),beams=len(m),total_weight_kN=j.self_weight_kN.sum(),
             vertical_reaction_kN=r[:,2].sum(),vertical_closure_kN=r[:,2].sum()-4.723613,
             point_only_common_joint_peak_vertical_change_mm=1000*dif[:,2].max(),
             gravity_plus_point_common_joint_peak_vertical_change_mm=total_diff,
             original_vs_fast_peak_vertical_error_mm=1000*err[2],
             original_vs_fast_peak_rotation_y_error_mrad=1000*err[4],
             original_loaded_Uz_mm=1000*u[idx,2],ref_force_at_loaded_node_kN=-(j.iloc[idx].self_weight_kN+1)))
        print(k,rows[-1]["original_loaded_Uz_mm"],flush=True)
    audit=pd.DataFrame(rows)
    assert audit.point_only_common_joint_peak_vertical_change_mm.max()<0.001
    audit.to_csv(args.output/"FEM_mesh_replay.csv",index=False)


if __name__=="__main__":
    main()
