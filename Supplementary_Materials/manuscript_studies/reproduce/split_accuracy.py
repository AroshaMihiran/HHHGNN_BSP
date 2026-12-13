"""Replay the archived validation-selected networks on the original mesh splits.

Usage: python split_accuracy.py PROJECT_ROOT FORWARD_CACHE MANUSCRIPT_DATA OUTPUT --workers 6
PROJECT_ROOT contains core/ and models/Final_Models/. MANUSCRIPT_DATA contains
checkpoints.json and scaffold_case_splits.csv. Each process uses one CPU thread.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data as ScaffoldData  # name serialized by the forward notebook

TARGETS = {"forward": ("Ux", "Uz", "Ry"), "inverse": ("EA", "EI", "KUx", "KUz", "KRy", "Sx", "Sz")}
UNITS = dict(zip((*TARGETS["forward"], *TARGETS["inverse"]),
                 ("mm","mm","mrad","MN","kN m2","kN/m","kN/m","kN m/rad","kN","kN")))
PARTITIONS = ("train","val","test")
COUNTS = {"forward": (6639,1444,1393), "inverse": (6631,1428,1418)}
MODELS = {}

def init(project, forward_cache, paper, selected_task=None, selected_models=None):
    global ID, FI, GRAPHS
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(project / "core"))
    import forward_inference as FI, inverse_data as ID
    from forward_architectures import build_model
    from inverse_architectures import build_inverse_model
    root = project / "models/Final_Models"
    GRAPHS = {"forward": forward_cache, "inverse": root / "inverse/cache_inv_v2_2_noD"}
    records = json.loads((paper / "checkpoints.json").read_text())
    for task, constructor, keep in (("forward", build_model, ("M1","M3","M4","M5","M7")),
                                    ("inverse", build_inverse_model, ("M1","M3","M4","M5","M7"))):
        if selected_task and task != selected_task:
            continue
        if selected_models:
            keep = tuple(m for m in keep if m in selected_models)
        members = {}
        for record in records:
            model_id = record["label"].replace("'", "")
            if record["task"] != task or model_id not in keep:
                continue
            path = root / record["inference_file"]
            assert sha256(path.read_bytes()).hexdigest() == record["inference_sha256"]
            assert record["best_weights_equal_inference_export"]
            ck = torch.load(path, weights_only=False, map_location="cpu")
            assert ck["split_fp"] == record["split_fingerprint"] and ck["best_epoch"] == record["selected_epoch"]
            net = constructor(ck["config"])
            net.load_state_dict(ck["state_dict"], strict=True)
            net.eval()
            members[model_id] = net
            if len(members) == 1:
                ref = ck
            assert ck["norm_fp"] == ref["norm_fp"] and ck["schema"] == ref["schema"]
            assert ck.get("drop_rules") == ref.get("drop_rules")
        assert set(members) == set(keep)
        defs = None
        if task == "forward":
            types = ref["edge_types"]
            norm = ref["norm"]
            defs = SimpleNamespace(EDGE_TYPES=types, HAS_ATTR=ref["has_attr"],
                                   TYPE_ID={t:i for i,t in enumerate(types)},
                                   F_OF_TYPE={t:len(mu) for t,mu in norm["emu"].items()})
        MODELS[task] = (members, ref, defs)

def observe(acc, key, y, p):
    assert len(y) and np.isfinite(p).all() and np.isfinite(y).all()
    d = p-y
    row = np.array([len(y), y.sum(), np.dot(y,y), np.dot(d,d),
                    np.abs(d).sum(), np.abs(y).sum(), y.min(), y.max(), 1])
    if key in acc:
        old = acc[key]
        old[:6] += row[:6]
        old[6] = min(old[6], row[6])
        old[7] = max(old[7], row[7])
        old[8] += 1
    else:
        acc[key] = row

@torch.inference_mode()
def replay(job):
    task, cases = job
    models, ck, defs = MODELS[task]
    norm = ck["norm"]
    acc = {}
    for case, split in cases:
        raw = torch.load(GRAPHS[task] / (case+".pt"), weights_only=False, map_location="cpu")
        assert raw.tag == case and raw.schema == ck["schema"] and not getattr(raw, "normalised", False)
        if task == "forward":
            d = FI.normalise_graph(raw, norm, defs)
            y = raw.y.double().numpy()
            mask = FI.prediction_mask(raw.conn_type, ck["drop_rules"])
            for name, model in models.items():
                pred = (model(d)*norm["ysd"]+norm["ymu"]).double().numpy()
                for i, key in enumerate(TARGETS[task]):
                    sel = mask[:,i]
                    observe(acc, (task,name,split,key), y[sel,i], pred[sel,i])
        else:
            d = ID.normalise(raw, norm)
            truth = (d.beam_y.double().exp().numpy(), d.link_y.double().exp().numpy(), d.force_y.double().numpy())
            masks = (d.beam_mask.numpy(), d.link_mask.numpy(), d.force_mask.numpy())
            groups = (TARGETS[task][:2], TARGETS[task][2:5], TARGETS[task][5:])
            for name, model in models.items():
                out = model(d)
                preds = (ID.denorm_beam(out["beam"],norm).double().exp().numpy(),
                         ID.denorm_link(out["link"],d.link_type_id,norm).double().exp().numpy(),
                         ID.denorm_force(out["force"],norm).double().numpy())
                for names, y, p, sel in zip(groups, truth, preds, masks):
                    for i, key in enumerate(names):
                        eligible = sel[:,i]
                        if eligible.any():
                            scale = .001 if key == "EA" else 1.
                            observe(acc, (task,name,split,key), y[eligible,i]*scale, p[eligible,i]*scale)
    return acc

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("project","forward_cache","paper","output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, help="pilot only, first N cases per task")
    p.add_argument("--task",choices=tuple(TARGETS))
    p.add_argument("--models",nargs="+",choices=["M1","M3","M4","M5","M7"])
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(args.paper / "scaffold_case_splits.csv").set_index("layout")
    jobs = []
    for task in ([args.task] if args.task else TARGETS):
        cases = split[task+"_split"].dropna()
        assert cases.index.is_unique and tuple(cases.value_counts()[list(PARTITIONS)]) == COUNTS[task]
        seq = list(cases.items())[:args.limit]
        jobs.extend((task, seq[i:i+32]) for i in range(0,len(seq),32))
    args_init = (args.project.resolve(),args.forward_cache.resolve(),args.paper.resolve(), args.task,args.models)
    combined = {}
    t = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=args_init) as pool:
        for i, batch in enumerate(pool.map(replay,jobs,chunksize=1), 1):
            for key,new in batch.items():
                if key in combined:
                    old = combined[key]
                    old[:6] += new[:6]
                    old[6] = min(old[6],new[6])
                    old[7] = max(old[7],new[7])
                    old[8] += new[8]
                else:
                    combined[key] = new
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} blocks, {time.perf_counter()-t:.1f} sec", flush=True)
    rows = []
    for (task,model,split,target),(n,sy,sy2,sse,sae,syabs,ymin,ymax,cases) in sorted(combined.items()):
        rmse = np.sqrt(sse/n)
        rows.append(dict(task=task, model=model, split=split,target=target,unit=UNITS[target],
                         cases=int(cases), observations=int(n), RMSE=rmse,MAE=sae/n,
                         R2=1-sse/(sy2-sy**2/n),WPE_percent=100*sae/syabs,
                         range_NRMSE_percent=100*rmse/(ymax-ymin),FEM_min=ymin,FEM_max=ymax,
                         range_NMAE_percent=100*(sae/n)/(ymax-ymin)))
    out = pd.DataFrame(rows)
    if args.limit is None:
        assert len(out) == 3*(len(args.models) if args.models else 5)*sum(len(TARGETS[t]) for t in ([args.task] if args.task else TARGETS))
        for row in rows:
            assert row["cases"] == COUNTS[row["task"]][PARTITIONS.index(row["split"])]
    out.to_csv(args.output/("split_accuracy_pilot.csv" if args.limit else "split_accuracy.csv"),index=False)

if __name__ == "__main__":
    main()
