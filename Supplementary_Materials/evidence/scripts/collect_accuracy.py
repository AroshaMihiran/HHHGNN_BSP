"""Collect complete held-out parity densities, with one common grid per output.

python collect_accuracy.py forward PROJECT GRAPH_CACHE --device cuda
python collect_accuracy.py inverse PROJECT GRAPH_CACHE
PROJECT is the original Bamboo_Scaffolding_Project directory and GRAPH_CACHE
contains its unnormalised forward graphs. Rendering only needs the bundled NPZs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
MODELS = ("A1","A3","A4","A5","A7")
FORWARD, INVERSE = ("Ux","Uz","Ry"), ("EA","EI","KUx","KUz","KRy","Sx","Sz")
SOFT = {"Ux":1.,"Uz":2.,"Ry":3.,"Sx":.001,"Sz":.05}
STEP, HALF = .045, 384


def axis(key,v):
    return np.arcsinh(v/SOFT[key]) if key in SOFT else np.log(v)


class Census:
    def __init__(self,task):
        self.task = task
        self.grid = {}
        self.totals = {}
        self.cases = {}
        split = pd.read_csv(DATA/"scaffold_case_splits.csv")
        self.expected = set(split.loc[split[task+"_split"].eq("test"),"layout"])
        assert len(self.expected) == (1393 if task=="forward" else 1418)

    def add(self,model,key,cases,x,y):
        if not len(x):
            return
        xy = np.array([x,y],dtype=np.float64)
        assert xy.shape[1] and np.isfinite(xy).all()
        if key not in SOFT:
            assert (xy>0).all()
        code = tuple(np.floor(axis(key,xy)/STEP).astype(int)+HALF)
        assert all(i.min()>=0 and i.max()<2*HALF for i in code)
        pair = model,key
        if pair not in self.grid:
            self.grid[pair] = np.zeros((2*HALF,2*HALF),dtype=np.int64)
            self.totals[pair] = np.zeros(6)
            self.cases[pair] = set()
        np.add.at(self.grid[pair],code,1)
        self.cases[pair].update(cases)
        x,y = xy
        e = y-x
        self.totals[pair] += [len(x),x.sum(),np.square(x).sum(),np.square(e).sum(),abs(e).sum(),abs(x).sum()]

    def save(self):
        out = {}
        rows = []
        ref = pd.read_csv(DATA/"split_accuracy.csv")
        ref = ref.loc[ref.split.eq("test") & ref.task.eq(self.task)].set_index(["model","target"])
        keys = FORWARD if self.task=="forward" else INVERSE
        for key in keys:
            full = [self.grid[(m,key)] for m in MODELS]
            for m in MODELS: assert self.cases[m,key] == self.expected
            idx = np.where(np.sum(full,axis=0)>0)
            low = min(idx[0].min(),idx[1].min())
            high = max(idx[0].max(),idx[1].max())+1
            out[key+"_edges"] = np.arange(low-HALF,high-HALF+1)*STEP
            for m,grid in zip(MODELS,full):
                counts = grid[low:high,low:high]
                out[m+"_"+key] = counts
                n,sx,sx2,sse,sae,sabs=self.totals[m,key]
                refrow=ref.loc[("M"+m[1:],key)]
                assert counts.sum()==int(n)==refrow.observations
                rmse,r2=np.sqrt(sse/n),1-sse/(sx2-sx*sx/n)
                scale=refrow.FEM_max-refrow.FEM_min
                rows.append((self.task,m,key,len(self.expected),int(n),refrow.unit,
                             rmse,sae/n,r2,100*rmse/scale,abs(rmse-refrow.RMSE),abs(r2-refrow.R2)))
        np.savez_compressed(DATA/(self.task+"_parity_cells.npz"),**out)
        df=pd.DataFrame(rows,columns=["task","model","target","test_cases","observations","unit",
                        "RMSE","MAE","R2","NRMSE_percent","difference_from_main_RMSE","difference_from_main_R2"])
        df.to_csv(DATA/(self.task+"_parity_metrics.csv"),index=False)
        print(df.to_string(index=False),flush=True)


def forward(root,cache,device,census):
    import torch
    from torch_geometric.data import Data
    # The original PyG graph cache was serialized from a training notebook.
    sys.modules["__main__"].ScaffoldData=Data
    sys.path.insert(0,str(root/"core"))
    from forward_architectures import build_model
    from forward_inference import normalise_graph,prediction_mask
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    records = json.loads((DATA/"checkpoints.json").read_text(encoding="utf-8"))
    nets={}
    for row in (r for r in records if r["task"]=="forward"):
        file=root/"models/Final_Models"/row["inference_file"]
        assert hashlib.sha256(file.read_bytes()).hexdigest()==row["inference_sha256"]
        ck=torch.load(file,weights_only=False,map_location="cpu")
        assert ck["split_fp"]=="0cefc944b0" and ck["norm_fp"]=="23edfac571a95c66"
        mid=ck["model_id"]
        if mid in ("A5","A7"):
            cols=["layout","model","split_fp"]+[k+"_"+v for k in ["U1","U3","R2"] for v in ["true","pred","kept"]]
            for f in pd.read_csv(file.parent/"test_predictions.csv",usecols=cols,chunksize=150000):
                assert f.model.eq(mid).all() and f.split_fp.eq(ck["split_fp"]).all()
                for key,col in zip(FORWARD,["U1","U3","R2"]):
                    v=f[f[col+"_kept"].eq(1)]
                    census.add(mid,key,v.layout.unique(),v[col+"_true"],v[col+"_pred"])
        else:
            m=build_model(ck["config"]);m.load_state_dict(ck["state_dict"],strict=True)
            nets[mid]=m.to(device).eval()
        if mid=="A1": base=ck
    norm=base["norm"]; types=base["edge_types"]
    defs=SimpleNamespace(EDGE_TYPES=types,HAS_ATTR=base["has_attr"],TYPE_ID={t:i for i,t in enumerate(types)},
                         F_OF_TYPE={t:len(mu) for t,mu in norm["emu"].items()})
    with torch.inference_mode():
        for i,case in enumerate(sorted(census.expected),1):
            g=torch.load(cache/(case+".pt"),weights_only=False,map_location="cpu")
            assert g.tag==case and g.schema==base["schema"]
            truth=g.y.double().numpy()
            mask=np.asarray(prediction_mask(g.conn_type,base["drop_rules"]),dtype=bool)
            d=normalise_graph(g,norm,defs).to(device)
            for m,net in nets.items():
                y=(net(d).cpu()*norm["ysd"]+norm["ymu"]).double().numpy()
                for c,k in enumerate(FORWARD):
                    keep=mask[:,c]
                    census.add(m,k,[case],truth[keep,c],y[keep,c])
            if i%200==0:print("Checkpoint replay",i,flush=True)


def inverse(root,census):
    folders=root/"models/Final_Models/inverse"
    for mid in MODELS:
        folder,=folders.glob(mid+"_*")
        def chunks(name,columns):
            for f in pd.read_csv(folder/(name+"_predictions.csv"),usecols=["model","split_fp","layout",*columns],chunksize=170000):
                assert f.split_fp.eq("c393df66cc").all() and f.model.eq(mid).all()
                yield f
        for f in chunks("member",["EA_true_kN","EA_pred_kN","EI_true_kNm2","EI_pred_kNm2"]):
            census.add(mid,"EA",f.layout.unique(),f.EA_true_kN*.001,f.EA_pred_kN*.001)
            census.add(mid,"EI",f.layout.unique(),f.EI_true_kNm2,f.EI_pred_kNm2)
        for f in chunks("link",["predicted","rigid","component","k_true","k_pred"]):
            for key,v in f[f.predicted & ~f.rigid].groupby("component"):
                assert key in INVERSE[2:5]
                census.add(mid,key,v.layout.unique(),v.k_true,v.k_pred)
        for f in chunks("node",["component","supervised","S_true_kN","S_pred_kN"]):
            for key,v in f[f.supervised].groupby("component"):
                assert key in ("Sx","Sz")
                census.add(mid,key,v.layout.unique(),v.S_true_kN,v.S_pred_kN)
        print("Inverse exports",mid,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=["forward","inverse"])
    parser.add_argument("project",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("--device", default="cuda")
    opt=parser.parse_args()
    table=Census(opt.task)
    if opt.task=="forward":forward(opt.project.resolve(),opt.cache.resolve(),opt.device,table)
    else:inverse(opt.project.resolve(),table)
    table.save()
