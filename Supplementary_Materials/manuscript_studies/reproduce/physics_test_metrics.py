"""Pool physical prediction errors over eligible targets on the original test meshes.

Run: python physics_test_metrics.py Final_Models manuscript/data manuscript/data
The second argument supplies the published parity checks, the third the output.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ("Ux", "Uz", "Ry", "EA", "EI", "KUx", "KUz", "KRy", "Sx", "Sz")
UNITS = ("mm", "mm", "mrad", "MN", "kN m²", "kN/m", "kN/m", "kN m/rad", "kN", "kN")


def extract(model_root, paper, output):
    final = "A7_hetero_full_phys"
    folders = {task: model_root / task / final for task in ("forward", "inverse")}
    stored = {k: [] for k in KEYS}
    population = {k: set() for k in KEYS}

    def records(task, filename, fields):
        for frame in pd.read_csv(folders[task]/filename, usecols=[*fields, "model", "layout", "split_fp"],
                                 chunksize=150000):
            assert frame.model.eq("A7").all()
            assert frame.split_fp.eq("0cefc944b0" if task == "forward" else "c393df66cc").all()
            yield frame

    def keep(key, subset, truth, prediction, factor=1):
        stored[key].append(subset[[truth, prediction]].to_numpy(dtype=float) * factor)
        population[key].update(subset.layout.unique())

    pairs = [("Ux", "U1"), ("Uz", "U3"), ("Ry", "R2")]
    cols = [raw+"_"+suffix for _,raw in pairs for suffix in ("true","pred","kept")]
    for f in records("forward", "test_predictions.csv", cols):
        for key, raw in pairs:
            keep(key, f[f[raw+"_kept"].eq(1)], raw+"_true", raw+"_pred")
    for f in records("inverse","member_predictions.csv",["cls","EA_true_kN","EA_pred_kN","EI_true_kNm2","EI_pred_kNm2"]):
        assert set(f.cls.unique()) <= {"stand","ledger","bracing"}
        keep("EA",f,"EA_true_kN","EA_pred_kN",.001)
        keep("EI",f,"EI_true_kNm2","EI_pred_kNm2")
    for f in records("inverse","link_predictions.csv",["component","predicted","rigid","k_true","k_pred"]):
        for key, g in f[f.predicted & ~f.rigid].groupby("component"):
            keep(key,g,"k_true","k_pred")
    for f in records("inverse","node_predictions.csv",["component","supervised","S_true_kN","S_pred_kN"]):
        for key,g in f[f.supervised].groupby("component"):
            keep(key,g,"S_true_kN","S_pred_kN")

    prior = pd.read_csv(paper/"response_parity_metrics.csv").set_index("component")
    rows = []
    for key, unit in zip(KEYS,UNITS):
        task = "forward" if key in KEYS[:3] else "inverse"
        y, p = np.concatenate(stored.pop(key)).T
        assert np.isfinite(y).all() and np.isfinite(p).all() and np.ptp(y)>0
        d = p-y
        mae = np.mean(np.abs(d))
        rmse = np.sqrt(np.mean(d*d))
        r2 = 1-np.sum(d*d)/np.sum((y-y.mean())**2)
        n_cases=len(population[key])
        assert n_cases==(1393 if task=="forward" else 1418)
        if key in prior.index:
            reference=prior.loc[key]
            np.testing.assert_allclose((len(y),r2,rmse),(reference.n_entities,
                                       reference.physical_R2,reference.physical_RMSE),rtol=2e-10)
        rows.append(dict(task=task,target=key,unit=unit,cases=n_cases,observations=len(y),R2=r2,
                         RMSE=rmse,MAE=mae,WPE_percent=100*mae/np.mean(np.abs(y)),
                         range_NRMSE_percent=100*rmse/np.ptp(y),FEM_min=y.min(),FEM_max=y.max()))
    output.mkdir(parents=True,exist_ok=True)
    archived=pd.DataFrame(rows).set_index(["task","target"]).sort_index()
    replay=pd.read_csv(paper/"split_accuracy.csv").query("model=='M7' and split=='test'").set_index(["task","target"]).sort_index()
    assert replay.index.equals(archived.index) and replay.observations.equals(archived.observations)
    for col in ["RMSE","MAE"]:
        np.testing.assert_allclose(replay[col], archived[col], rtol=.005)
    for col in ["FEM_min","FEM_max"]:
        np.testing.assert_allclose(replay[col], archived[col], rtol=5e-5,atol=1e-10)
    table=replay.drop(columns=["model","split"]).reset_index()
    table["range_NMAE_percent"] = 100*table.MAE/(table.FEM_max-table.FEM_min)
    table.to_csv(output/"physics_test_metrics.csv",index=False)
    print(table[["target","observations","R2","RMSE","MAE","range_NMAE_percent","range_NRMSE_percent"]].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("model_root","paper","output"):
        parser.add_argument(name,type=Path)
    extract(**vars(parser.parse_args()))
