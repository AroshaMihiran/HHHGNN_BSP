"""Extract ground and putlog losses after checking the registered training-history hashes.

python extract_boundary_histories.py FINAL_MODELS TRAINING_CURVES_PROVENANCE.csv OUTDIR
"""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd


def extract(models, register, output):
    output.mkdir(parents=True,exist_ok=True)
    coverage=[]
    for r in pd.read_csv(register).itertuples(index=False):
        path=models/r.history
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r.history_sha256
        df=pd.read_csv(path).set_index("epoch")
        assert list(df.index)==list(range(1,int(r.last_epoch)+1))
        mid=path.parent.name.split("_")[0]
        for phase,short in (("training","tr"),("validation","va")):
            columns=[short+"_"+c for c in ["Fx","Fz","My"]]
            term=df[columns].dropna()
            assert all(len(df[k].dropna())==len(term) for k in columns)
            groups={"equilibrium":term.sum(axis=1)}
            if r.task=="forward" and mid=="A7":
                np.testing.assert_allclose(3*groups["equilibrium"], df.loc[term.index,short+"_PHYS"],rtol=1e-5)
            if r.task=="inverse" and phase=="validation":
                np.testing.assert_allclose(groups["equilibrium"],df[short+"_EQ"],rtol=1e-5)
            for group,label in (("BASE","ground"),("PUT","putlog")):
                series=df.get(short+"_"+group,pd.Series(dtype=float)).dropna()
                if not series.empty:
                    assert len(series)==1000 and r.task=="forward" and mid=="A7"
                groups[label]=series
            for target,values in groups.items():
                coverage.append(dict(task=r.task,model=mid,split=phase,quantity=target,
                                      first_epoch=values.index.min() if len(values) else "",
                                      last_epoch=values.index.max() if len(values) else "",
                                      measured_epochs=len(values),history_sha256=r.history_sha256))
        if r.task=="forward" and mid=="A7":
            bd=df[["tr_BASE","va_BASE","tr_PUT","va_PUT"]].rename(columns={
                "tr_BASE":"training_ground","va_BASE":"validation_ground",
                "tr_PUT":"training_putlog","va_PUT":"validation_putlog"})
            assert len(bd.dropna())==1000 and np.isfinite(bd.values).all() and np.all(bd.values>=0)
            bd.to_csv(output/"forward_boundary_histories.csv")
    pd.DataFrame(coverage).to_csv(output/"epoch_diagnostic_coverage.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for n in ["models","register","output"]:p.add_argument(n,type=Path)
    a=p.parse_args();extract(a.models,a.register,a.output)
