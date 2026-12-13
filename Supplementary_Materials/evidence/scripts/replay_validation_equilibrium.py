"""Evaluate the five selected forward checkpoints on their original validation cases.

python replay_validation_equilibrium.py SUPPLEMENT DATASET GRAPH_CACHE OUTPUT_CSV
The supplement provides code/, models/, and evidence/data/scaffold_case_splits.csv.
DATASET and GRAPH_CACHE are the full raw scaffold and original PyG graph collections.
"""
from argparse import ArgumentParser
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import pandas as pd


def prepare(arguments):
    case_dir, code_dir, rules = arguments
    sys.path.insert(0,str(code_dir)) if str(code_dir) not in sys.path else None
    from forward_equilibrium import build_physics
    joints=pd.read_csv(case_dir/"Joint_coordinate_FEM.csv")
    members=pd.read_csv(case_dir/"Member.csv")
    links=pd.read_csv(case_dir/"Link.csv")
    operator=build_physics(members,links,joints,joints.Connection_Type.astype(str).tolist(),rules)
    return joints.Joint_ID.tolist(),operator


def replay(args):
    import torch
    from torch_geometric.data import Data
    sys.modules["__main__"].ScaffoldData=Data
    code=args.supplement/"code"
    sys.path.insert(0,str(code))
    from forward_architectures import build_model
    from forward_input import normalise_graph
    from forward_equilibrium import phys_scale,residuals
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    cases=pd.read_csv(args.supplement/"evidence/data/scaffold_case_splits.csv")
    cases=sorted(cases.loc[cases.forward_split.isin(["val","validation"]),"layout"])
    assert len(cases)==1444
    manifest=json.loads((args.supplement/"models/checkpoints.json").read_text("utf8"))
    networks={}
    epochs={}
    for fit in (row for row in manifest if row["task"]=="forward"):
        path=args.supplement/"models"/fit["checkpoint"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==fit["sha256"]
        ck=torch.load(path,map_location="cpu",weights_only=False)
        assert ck["norm_fp"]=="23edfac571a95c66" and ck["split_fp"]=="0cefc944b0"
        mid=ck["model_id"]
        model=build_model(ck["config"])
        model.load_state_dict(ck["state_dict"],strict=True)
        networks[mid]=model.to(args.device).eval()
        epochs[mid]=ck["epoch"]
        if mid=="A1":
            schema=ck["schema"]; rules=ck["drop_rules"]; norm=ck["norm"]; types=ck["edge_types"]
            defs=SimpleNamespace(EDGE_TYPES=types,HAS_ATTR=ck["has_attr"],TYPE_ID={key:i for i,key in enumerate(types)},
                                 F_OF_TYPE={key:len(value) for key,value in norm["emu"].items()})
    sigma=norm["ysd"].numpy()/1000.
    output=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, torch.inference_mode():
        order=iter(cases);waiting=deque()
        def schedule():
            case=next(order,None)
            if case:waiting.append((case,pool.submit(prepare,(args.dataset/case,code,rules))))
        for i in range(2*args.workers):schedule()
        while waiting:
            case,future=waiting.popleft()
            schedule()
            ids,P=future.result()
            raw=torch.load(args.cache/(case+".pt"),map_location="cpu",weights_only=False)
            assert raw.tag==case and raw.schema==schema and list(raw.joint_id)==ids
            g=normalise_graph(raw,norm,defs).to(args.device)
            scale=phys_scale(P,len(ids),sigma)
            for mid,model in networks.items():
                pred=(model(g).cpu()*norm["ysd"]+norm["ymu"]).numpy().astype(float)/1000.
                terms=residuals(P,pred,scale)
                row=dict(layout=case,model=mid,epoch=epochs[mid])
                for component in ("Fx","Fz","My"):
                    r=terms[component]
                    row["n_"+component]=r["n"]
                    row["sse_"+component]=np.square(r["norm"]).sum()
                row["EQ"]=sum(row["sse_"+k]/row["n_"+k] for k in ("Fx","Fz","My") if row["n_"+k])
                assert np.isfinite(row["EQ"])
                output.append(row)
            if len(output)%1000==0:
                print(len(output)//5,"of",len(cases),"validation cases",flush=True)
    result=pd.DataFrame(output)
    assert len(result)==5*len(cases)
    result.to_csv(args.output,index=False)
    print(result.groupby("model").EQ.quantile([.25,.5,.75]).unstack().to_string(),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("supplement","dataset","cache","output"):p.add_argument(name,type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--workers",type=int,default=6)
    replay(p.parse_args())
