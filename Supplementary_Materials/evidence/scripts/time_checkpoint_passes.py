"""Repeat same-host, single-graph timings for all ten selected checkpoints.

python time_checkpoint_passes.py PROJECT FORWARD_CACHE
Run in the original CUDA-enabled PyTorch environment. Reads the twelve timed
cases in case_costs.csv. Graph preparation and tensor transfers precede the clock.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data as ScaffoldData

DATA=Path(__file__).resolve().parents[1]/"data"

def run(project,fcache):
    sys.path.insert(0,str(project/"core"))
    import forward_inference as FW
    import inverse_data as ID
    from forward_architectures import build_model
    from inverse_architectures import build_inverse_model
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    records=json.loads((DATA/"checkpoints.json").read_text())
    cases=pd.read_csv(DATA/"case_costs.csv").query("stage=='fem'").groupby("layout").joints.first()
    assert len(cases)==12 and cases.min()==264 and cases.max()==1696
    models={}
    for record in records:
        task=record["task"]
        f=project/"models/Final_Models"/record["inference_file"]
        assert hashlib.sha256(f.read_bytes()).hexdigest()==record["inference_sha256"]
        ck=torch.load(f,weights_only=False,map_location="cpu")
        net=(build_model if task=="forward" else build_inverse_model)(ck["config"])
        net.load_state_dict(ck["state_dict"],strict=True)
        models[task,ck["model_id"]]=(net.eval().to("cuda"),ck)
    assert len(models)==10
    seed=20261209
    rng=np.random.default_rng(seed)
    rows=[]
    with torch.inference_mode():
        for name,n in cases.items():
            for task in ("forward","inverse"):
                models_here=[q for q in models if q[0]==task]
                ref=models[models_here[0]][1]
                root=fcache if task=="forward" else project/"models/Final_Models/inverse/cache_inv_v2_2_noD"
                raw=torch.load(root/(name+".pt"),weights_only=False,map_location="cpu")
                if task=="forward":
                    types=ref["edge_types"]; norm=ref["norm"]
                    defs=SimpleNamespace(EDGE_TYPES=types,HAS_ATTR=ref["has_attr"],TYPE_ID={t:i for i,t in enumerate(types)},
                                         F_OF_TYPE={t:len(mu) for t,mu in norm["emu"].items()})
                    d=FW.normalise_graph(raw,norm,defs).to("cuda")
                else:d=ID.normalise(raw,ref["norm"]).to("cuda")
                for rep in range(-5,20):
                    for ix in rng.permutation(len(models_here)):
                        key=models_here[ix]; net,_=models[key]
                        torch.cuda.synchronize()
                        start=time.perf_counter(); net(d); torch.cuda.synchronize()
                        seconds=time.perf_counter()-start
                        if rep>=0: rows.append((name,task,key[1],int(n),rep,seconds))
            print(name,flush=True)
    f=pd.DataFrame(rows,columns=["case","task","model","joints","repeat","seconds"])
    assert len(f)==2400
    f.to_csv(DATA/"ten_checkpoint_passes.csv",index=False)
    med=f.groupby(["task","model","case"]).seconds.median().reset_index()
    result=med.groupby(["task","model"]).seconds.agg(cases="count",median_ms=lambda a:1000*a.median(),
          q25_ms=lambda a:1000*a.quantile(.25),q75_ms=lambda a:1000*a.quantile(.75))
    result.to_csv(DATA/"ten_checkpoint_pass_summary.csv")
    print(result,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path);p.add_argument("forward_cache",type=Path)
    a=p.parse_args();run(a.project.resolve(),a.forward_cache.resolve())
