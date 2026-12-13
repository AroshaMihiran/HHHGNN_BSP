"""Validate the archived epochs, constraint losses and forward checkpoint scores.

python check_epoch_diagnostics.py DATA_DIR
DATA_DIR also contains scaffold_case_splits.csv from the study.
"""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile
import hashlib
import io

import numpy as np
import pandas as pd


def check(data):
    curves=pd.read_csv(data/"training_curves.csv")
    register=pd.read_csv(data/"training_curves_provenance.csv")
    cover=pd.read_csv(data/"epoch_diagnostic_coverage.csv")
    boundary=pd.read_csv(data/"forward_boundary_histories.csv").set_index("epoch")
    scores=pd.read_csv(data/"forward_validation_checkpoint_eq.csv.gz")
    summary=pd.read_csv(data/"forward_validation_checkpoint_eq_summary.csv").set_index("model")
    inverse_summary=pd.read_csv(data/"inverse_validation_checkpoint_eq_summary.csv").set_index("model")
    splits=pd.read_csv(data/"scaffold_case_splits.csv")
    layouts=set(splits.loc[splits.forward_split.isin(["val","validation"]),"layout"])
    inverse_layouts=set(splits.loc[splits.inverse_split.isin(["val","validation"]),"layout"])
    assert len(inverse_layouts)==1428 and len(inverse_summary)==5 and inverse_summary.index.is_unique
    assert len(layouts)==1444 and len(scores)==7220 and len(cover)==60
    assert len(curves)==6778 and len(register)==10
    with ZipFile(data/"original_training_histories.zip") as archive:
        assert set(archive.namelist())==set(register.history)
        for r in register.itertuples():
            raw=archive.read(r.history)
            assert hashlib.sha256(raw).hexdigest()==r.history_sha256
            table=pd.read_csv(io.BytesIO(raw)).set_index("epoch")
            series=curves.loc[curves.task.eq(r.task)&curves.model.eq(r.model)].set_index("epoch")
            np.testing.assert_array_equal(series.index,table.index)
            mid=r.history.split("/")[1].split("_")[0]
            for split,pre in [("training","tr"),("validation","va")]:
                stored=pre+("_TOT" if r.task=="forward" else "_SUP")
                np.testing.assert_allclose(series[split+"_mse"],table[stored],rtol=1e-9)
                eq=table[[pre+"_"+c for c in ["Fx","Fz","My"]]].sum(axis=1,min_count=3)
                np.testing.assert_allclose(series[split+"_eq"],eq,rtol=1e-8,equal_nan=True)
                for key,source in [("equilibrium",eq),("ground",table.get(pre+"_BASE")),
                                   ("putlog",table.get(pre+"_PUT"))]:
                    n=cover.loc[cover.task.eq(r.task)&cover.model.eq(mid)&
                                cover.split.eq(split)&cover.quantity.eq(key),"measured_epochs"].item()
                    assert n==(0 if source is None else source.notna().sum())
                    if key!="equilibrium" and n:
                        assert r.task=="forward" and mid=="A7"
                        np.testing.assert_allclose(source,boundary[split+"_"+key],rtol=1e-9)
            if r.task=="inverse":
                selected=series.loc[series.is_selected.eq(1)].index.item()
                saved=inverse_summary.loc[mid]
                assert saved.history_sha256==r.history_sha256
                assert selected==r.selected_epoch==saved.checkpoint_epoch
                assert saved.validation_cases==len(inverse_layouts)
                assert len(table)==table.va_EQ.notna().sum()==500
                terms=table.loc[selected,["va_Fx","va_Fz","va_My"]].astype(float)
                np.testing.assert_allclose(terms,saved[["Fx","Fz","My"]].astype(float),rtol=1e-9)
                np.testing.assert_allclose(terms.sum(),saved.unweighted_EQ,rtol=1e-9)
                np.testing.assert_allclose(saved.logged_EQ,table.loc[selected,"va_EQ"],rtol=1e-9)
                np.testing.assert_allclose(saved.unweighted_EQ,saved.logged_EQ,rtol=2e-6)
            if r.task=="forward":
                q=scores[scores.model==mid].sort_values("layout").reset_index(drop=True)
                assert set(q.layout)==layouts and len(q)==len(layouts) and q.epoch.eq(r.selected_epoch).all()
                case_eq=sum((q["sse_"+c]/q["n_"+c].replace(0,np.nan)).fillna(0)
                            for c in ["Fx","Fz","My"])
                np.testing.assert_allclose(q.EQ,case_eq,rtol=1e-9)
                batches=q.groupby(q.index//256).sum(numeric_only=True)
                parts=[(batches["sse_"+c]/batches["n_"+c]).mean() for c in ["Fx","Fz","My"]]
                row=summary.loc[mid]
                np.testing.assert_allclose(parts,row[["Fx","Fz","My"]].astype(float),rtol=1e-9)
                np.testing.assert_allclose(sum(parts),row.unweighted_EQ,rtol=1e-9)
                if mid=="A7":
                    logged=series.loc[r.selected_epoch,"validation_eq"]
                    assert abs(sum(parts)-logged)<3e-9
    print("Verified 6,778 epochs, 4,000 boundary records, 7,220 forward checkpoint/case scores, and all five inverse checkpoint EQ values.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    check(parser.parse_args().data)
