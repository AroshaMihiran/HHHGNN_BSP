"""Calculate case-level NRMSE for finite, supervised vertical lashing springs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd


def score_models(weights, data):
    accuracy = pd.read_csv(data / "split_accuracy.csv")
    target = accuracy.query("task == 'inverse' and split == 'test' and target == 'KUz'")
    assert target.FEM_min.nunique() == target.FEM_max.nunique() == 1
    width = target.FEM_max.iloc[0] - target.FEM_min.iloc[0]
    archived = pd.read_csv(data / "archived_test_rmse.csv").query(
        "task == 'inverse' and target == 'KUz'").set_index("model")
    splits = pd.read_csv(data / "scaffold_case_splits.csv")
    test_cases = set(splits.loc[splits.inverse_split.eq("test"), "layout"])
    results = []
    for name in ("A1_graph", "A3_hetero_base", "A4_hetero_base_bay",
                 "A5_hetero_full", "A7_hetero_full_phys"):
        model = "M" + name[1]
        chunks = []
        fields = ["layout", "split_fp", "link_type", "predicted", "rigid",
                  "component", "k_true", "k_pred"]
        for block in pd.read_csv(weights/"inverse"/name/"link_predictions.csv",
                                 usecols=fields, chunksize=150000):
            active = block.loc[block.predicted & ~block.rigid & block.component.eq("KUz")]
            assert active.split_fp.eq("c393df66cc").all()
            assert set(active.link_type) <= {"stand-ledger", "bracing-corner", "bracing-bracing"}
            assert np.isfinite(active[["k_true", "k_pred"]]).all().all()
            error = active.k_pred - active.k_true
            chunks.append(error.pow(2).groupby(active.layout).agg(["sum","count"]))
        by_case = pd.concat(chunks).groupby(level=0).sum()
        assert set(by_case.index) == test_cases and len(by_case) == 1418
        assert by_case["count"].sum() == archived.loc[model, "n"] == 121590
        pooled = np.sqrt(by_case["sum"].sum() / by_case["count"].sum())
        np.testing.assert_allclose(pooled, archived.loc[model, "pooled_RMSE"], rtol=1e-10)
        values = 100 * np.sqrt(by_case["sum"] / by_case["count"]) / width
        results.append(pd.DataFrame({"task":"inverse", "model":model, "case":by_case.index,
                                    "component":"KUz", "value":values.to_numpy()}))
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("weights", "data", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    scores = score_models(args.weights, args.data)
    scores.to_csv(args.output, index=False, compression={"method":"gzip", "mtime":0})
    print(f"Verified {len(scores)} case scores; NRMSE range {scores.value.min():.4g} to {scores.value.max():.4g} percent.")
