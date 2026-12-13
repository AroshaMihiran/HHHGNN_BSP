"""Check the evidence archive and parity populations, then print the paired timing ratios."""
import hashlib
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np

e=Path(__file__).resolve().parents[1]
register=pd.read_csv(e/"archives/contents_sha256.csv")
assert set(register.archive)=={p.name for p in (e/"archives").glob("*.zip")}
for r in register.itertuples():
    p=e/"archives"/r.archive
    assert p.stat().st_size==r.bytes and hashlib.sha256(p.read_bytes()).hexdigest()==r.sha256
    with ZipFile(p) as z:
        assert len(z.namelist())==r.members and z.testzip() is None
for task,k in [("forward",15),("inverse",35)]:
    counts=np.load(e/"data"/(task+"_parity_cells.npz"))
    table=pd.read_csv(e/"data"/(task+"_parity_metrics.csv"))
    assert len(table)==k and not table.duplicated(["model","target"]).any()
    assert (table.test_cases==(1393 if task=="forward" else 1418)).all()
    for row in table.itertuples():
        cells=counts[row.model+"_"+row.target]
        n=len(counts[row.target+"_edges"])-1
        assert cells.shape==(n,n) and cells.sum()==row.observations and np.all(cells>=0)
timed=pd.read_csv(e/"data/case_costs.csv").groupby(["layout","stage"]).seconds.median().unstack().dropna(subset=["fem"])
ratio=timed.fem/(timed.forward_graph+timed.forward_prediction)
assert len(ratio)==12 and 1.650 < ratio.median() < 1.652
gpu=pd.read_csv(e/"data/ten_checkpoint_passes.csv")
assert len(gpu)==2400 and gpu.groupby(["task","model","case"]).size().eq(20).all()
print(f"Verified {len(register)} experimental archives, 50 parity distributions, and twelve paired timings.")
print(f"Median forward workflow speed ratio {ratio.median():.3f}; cached GPU pass {np.median(timed.fem/timed.forward_prediction):.2f}.")
