"""Compare frozen inverse HHH and HHH+Phy force exports at identical test joints.

Usage: python test_load_reaction_accuracy.py Final_Models/inverse DATASET manuscript/data
RMSE pools squared errors over joints before taking the square root. Load signs are
global, upwards positive. All force values and errors in the output tables are kN.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("A5_hetero_full", "A7_hetero_full_phys")
MODEL_LABELS = ("HHH", "HHH+Phy")
EXPORT_COLS = ["model", "layout", "joint_id", "population", "component", "supervised",
               "S_true_kN", "S_pred_kN", "split_fp"]
LOAD_COLS = ["Joint_ID", "Connection_Type", "has_putlog", "restrain_U1",
             "self_weight_kN", "working_load_kN", "impact_load_kN", "wind_load_kN"]


def load_cases(inverse, datasets, paper):
    split = pd.read_csv(paper / "scaffold_case_splits.csv").query("inverse_split=='test'")
    cases = set(split.layout)
    assert len(split) == len(cases) == 1418
    readers = [pd.read_csv(inverse / folder / "node_predictions.csv", usecols=EXPORT_COLS,
                           chunksize=160000, float_precision="round_trip") for folder in MODELS]
    seen = set()
    tail = None
    for a, b in zip(*readers, strict=True):
        assert a.model.eq("A5").all() and b.model.eq("A7").all()
        assert a.split_fp.eq("c393df66cc").all()
        keys = [c for c in EXPORT_COLS if c not in ["model", "S_pred_kN"]]
        pd.testing.assert_frame_equal(a[keys], b[keys])
        pair = a[keys[:-1]].copy()
        pair["p5"] = a.S_pred_kN
        pair["p7"] = b.S_pred_kN
        if tail is not None:
            pair = pd.concat([tail, pair], ignore_index=True)
        final_case = pair.layout.iat[-1]
        tail = pair.loc[pair.layout == final_case]
        for case, rows in pair.loc[pair.layout != final_case].groupby("layout", sort=False):
            assert case in cases and case not in seen
            seen.add(case)
            yield case, rows, datasets / case / "Joint_coordinate_FEM.csv"
    assert tail is not None and tail.layout.nunique() == 1
    case = tail.layout.iat[0]
    assert case in cases and case not in seen
    yield case, tail, datasets / case / "Joint_coordinate_FEM.csv"
    assert seen | {case} == cases


def case_errors(case, rows, case_path):
    j = pd.read_csv(case_path, usecols=LOAD_COLS).set_index("Joint_ID")
    assert j.index.is_unique
    columns = ["self_weight_kN", "working_load_kN", "impact_load_kN", "wind_load_kN"]
    weights = j[columns].fillna(0).to_numpy().T
    assert np.all(weights[:3] >= 0) and np.all(weights[3] == 0)
    sw, working, impact = -weights[:3]
    applied = sw + working + impact
    base = j.Connection_Type.isin(["standard-base", "bracing-base-offset"]).to_numpy()
    putlog = (j.has_putlog.fillna(0).eq(1) & j.restrain_U1.fillna(0).eq(1)).to_numpy() & ~base
    free = ~base
    live = working + impact
    result = []
    for component in ("Sx", "Sz"):
        d = rows.loc[rows.component == component].set_index("joint_id")
        assert d.index.is_unique and len(d) == len(j)
        d = d.loc[j.index]
        supervised = base | putlog if component == "Sx" else np.ones(len(j), dtype=bool)
        np.testing.assert_array_equal(d.supervised, supervised)
        np.testing.assert_array_equal(d.population.eq("ground").to_numpy(), base)
        np.testing.assert_array_equal(d.population.eq("putlog").to_numpy(), putlog)
        y = d.S_true_kN.to_numpy()
        predictions = d[["p5","p7"]].to_numpy()
        assert np.isfinite(predictions).all() and np.isfinite(y).all()
        if component == "Sz":
            np.testing.assert_allclose(y[free], applied[free], rtol=2e-6, atol=2e-6)
            groups = [
                ("vertical_ground_reaction", base, applied),
                ("live_load_all_free_joints", free, sw),
                ("live_load_at_loaded_free_joints", free & (live != 0), sw),
                ("working_only_at_loaded_free_joints", free & (working != 0) & (impact == 0), sw),
                ("impact_only_at_loaded_free_joints", free & (impact != 0) & (working == 0), sw),
                ("coincident_working_and_impact_load", free & (impact != 0) & (working != 0), sw),
            ]
        else:
            groups = [("horizontal_putlog_reaction", putlog, np.zeros(len(j)))]
        for group, mask, subtract in groups:
            if not mask.any():
                continue
            ref = y[mask] - subtract[mask]
            pred = predictions[mask] - subtract[mask, None]
            error = pred - ref[:, None]
            sse = (error**2).sum(axis=0)
            result.append((case, component, group, len(ref), *sse))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inverse", "dataset", "paper_data"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    records = []
    for i, load_case in enumerate(load_cases(args.inverse,args.dataset,args.paper_data), 1):
        records.extend(case_errors(*load_case))
        if i % 250 == 0:
            print(f"Checked {i} inverse test cases", flush=True)
    by_case = pd.DataFrame(records, columns=["case", "component", "group", "joints",
                                             "HHH_sse_kN2","HHH_Phys_sse_kN2"])
    assert not by_case.duplicated(["case","group"]).any()
    reference = pd.read_csv(args.paper_data / "split_accuracy.csv").query(
        "task=='inverse' and model=='M5' and split=='test'").set_index("target")
    expected = pd.read_csv(args.paper_data/"vertical_force_by_restraint.csv")
    pooled = []
    for (c,group), frame in by_case.groupby(["component","group"],sort=True):
        n = frame.joints.sum()
        rmse = np.sqrt(frame[["HHH_sse_kN2","HHH_Phys_sse_kN2"]].sum().to_numpy()/n)
        amplitude = reference.at[c,"FEM_max"] - reference.at[c,"FEM_min"]
        if group in ("vertical_ground_reaction","live_load_all_free_joints"):
            g = {"vertical_ground_reaction":"ground_support", "live_load_all_free_joints":"vertically_free"}[group]
            check = expected[expected.group.eq(g)].set_index("name").loc[list(MODEL_LABELS)]
            assert (check.n_joints == n).all()
            np.testing.assert_allclose(rmse,check.pooled_RMSE_kN,rtol=3e-12)
        better = int((frame.HHH_Phys_sse_kN2 < frame.HHH_sse_kN2).sum())
        pooled.append((group, c, len(frame), int(n), *rmse, 100 * (1-rmse[1]/rmse[0]),
                       amplitude, *(100*rmse/amplitude), better))
    result = pd.DataFrame(pooled,columns=["group","component","cases","joints",
                         "HHH_RMSE_kN","HHH_Phys_RMSE_kN","RMSE_reduction_percent",
                         "full_test_net_force_range_kN","HHH_NRMSE_percent","HHH_Phys_NRMSE_percent",
                         "cases_with_lower_physics_RMSE"])
    by_case.to_csv(args.paper_data/"test_load_reaction_paired_cases.csv.gz",index=False,
                   compression={"method":"gzip","mtime":0})
    result.to_csv(args.paper_data/"test_load_reaction_pooled.csv",index=False)
    print(result.to_string(index=False))

if __name__ == "__main__":
    main()
