"""Check split counts and ranges, and reconcile test RMSE with archived predictions.

Usage: python verify_split_accuracy.py PROJECT_ROOT MANUSCRIPT_DATA OUTPUT
Use --references-only before split_accuracy.csv is available.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd


def reference_metrics(project, output):
    root = project/"models/Final_Models"
    f = pd.read_csv(root/"forward/comparison_data/pooled_RMSE_reconciliation.csv")
    models = ("A1", "A3", "A4", "A5", "A7")
    f = f[f.model.isin(models)].copy()
    f["task"] = "forward"
    f["model"] = f.model.str.replace("A","M")
    f["target"] = f.target.map({"U1":"Ux","U3":"Uz","R2":"Ry"})
    columns = ["task","model","target","n","pooled_RMSE"]
    rows = f[columns].to_dict("records")
    for name in ("A1_graph","A3_hetero_base","A4_hetero_base_bay","A5_hetero_full","A7_hetero_full_phys"):
        folder = root/"inverse"/name
        model = name.split("_")[0].replace("A","M")
        errors = defaultdict(lambda: [0,0.])

        def record(component, yt, yp, scale=1.):
            diff = (yp.to_numpy()-yt.to_numpy())*scale
            assert np.isfinite(diff).all()
            errors[component][0] += len(diff)
            errors[component][1] += np.dot(diff,diff)

        mem_columns = ["EA_true_kN","EA_pred_kN","EI_true_kNm2","EI_pred_kNm2","cls"]
        for frame in pd.read_csv(folder/"member_predictions.csv",usecols=mem_columns,chunksize=100000):
            assert set(frame.cls.unique()) <= {"stand","ledger","bracing"}
            record("EA",frame.EA_true_kN,frame.EA_pred_kN,.001)
            record("EI",frame.EI_true_kNm2,frame.EI_pred_kNm2)
        for frame in pd.read_csv(folder/"link_predictions.csv",usecols=["predicted","rigid","component","k_true","k_pred"],
                                 chunksize=100000):
            for target, g in frame[frame.predicted & ~frame.rigid].groupby("component"):
                record(target,g.k_true,g.k_pred)
        for frame in pd.read_csv(folder/"node_predictions.csv",usecols=["component","supervised","S_pred_kN","S_true_kN"],
                                 chunksize=100000):
            for target, g in frame[frame.supervised].groupby("component"):
                record(target,g.S_true_kN,g.S_pred_kN)
        for target,(n,sse) in errors.items():
            rows.append(dict(task="inverse",model=model,target=target,n=n,pooled_RMSE=np.sqrt(sse/n)))
    reference = pd.DataFrame(rows)
    assert len(reference) == 50
    reference.to_csv(output/"archived_test_rmse.csv",index=False)
    return reference


def verify(accuracy, reference, paper, output):
    test = accuracy[accuracy.split.eq("test")]
    check = test.merge(reference,on=["task","model","target"],validate="one_to_one")
    assert len(check) == 50 and (check.observations==check.n).all()
    check["relative_difference"] = (check.RMSE/check.pooled_RMSE-1)
    check[["task","model","target","observations","RMSE","pooled_RMSE","relative_difference"]].to_csv(
        output/"split_accuracy_test_check.csv",index=False)
    # CPU single-graph and archived accelerator inference differ slightly.
    # A half-percent check catches mask, transformation and checkpoint regressions.
    np.testing.assert_allclose(check.RMSE,check.pooled_RMSE,rtol=.005,atol=0.)
    for task in ("forward","inverse"):
        df = pd.read_csv(paper/(task+"_feature_ranges.csv"))
        ranges = df[df.role.str.contains("target")].copy()
        ranges["target"] = ranges.channel.str.removeprefix("ln").replace({"U1":"Ux","U3":"Uz","R2":"Ry"})
        ea = ranges.target.eq("EA")
        ranges.loc[ea,["physical_min","physical_max"]] *= .001
        summary = ranges.groupby(["target","split"]).agg(n=("observations","sum"),lo=("physical_min","min"),
                                                         hi=("physical_max","max")).reset_index()
        compared = accuracy[accuracy.task.eq(task)].merge(summary,on=["target","split"],validate="many_to_one")
        assert len(compared)==len(accuracy[accuracy.task.eq(task)]) and (compared.n==compared.observations).all()
        np.testing.assert_allclose(compared[["FEM_min","FEM_max"]],compared[["lo","hi"]],rtol=5e-9,atol=1e-11)
    print("Largest relative test RMSE difference compared with archived per-entity predictions:",
          check.relative_difference.abs().max())
    rank = check.relative_difference.abs().nlargest(5).index
    print(check.loc[rank,["task","model","target","relative_difference"]].to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("project","paper","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--references-only",action="store_true")
    a = p.parse_args()
    reference = reference_metrics(a.project,a.output)
    if not a.references_only:
        verify(pd.read_csv(a.output/"split_accuracy.csv"),reference,a.paper,a.output)

if __name__ == "__main__":
    main()
