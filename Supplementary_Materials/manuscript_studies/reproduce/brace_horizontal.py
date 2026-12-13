"""Score supervised brace Ux on the 1,393 native forward test cases and the worked ledger.

Run with the original PyTorch environment. PROJECT contains core/ and models/Final_Models.
CACHE contains the original unnormalised forward graphs. EDITION contains the manuscript data.
"""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import os
import sys
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data as ScaffoldData

NAMES = dict(A1="GNN", A3="H", A4="HH", A5="HHH", A7="HHH+Phy")


def native(project, cache, edition, out):
    sys.path.insert(0, str(project/"core"))
    from forward_architectures import build_model
    from forward_inference import normalise_graph, prediction_mask
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    root = project/"models/Final_Models"
    manifest = json.loads((edition/"data/checkpoints.json").read_text())
    checks = pd.read_csv(root/"forward/comparison_data/per_layout_metrics.csv").set_index(["model","layout"])
    cases = sorted(pd.read_csv(edition/"data/scaffold_case_splits.csv").query("forward_split=='test'").layout)
    assert len(set(cases)) == len(cases) == 1393
    replay, exports, fingerprints = {}, {}, set()
    for row in (r for r in manifest if r["task"]=="forward"):
        f = root/row["inference_file"]
        assert hashlib.sha256(f.read_bytes()).hexdigest()==row["inference_sha256"]
        ck = torch.load(f, weights_only=False, map_location="cpu")
        mid = ck["model_id"]
        fingerprints.add((ck["schema"],ck["norm_fp"],ck["split_fp"],json.dumps(ck["drop_rules"],sort_keys=True)))
        assert ck["split_fp"] == row["split_fingerprint"]
        if mid in ("A5","A7"):
            exports[mid] = f.parent/"test_predictions.csv"
        else:
            net = build_model(ck["config"])
            net.load_state_dict(ck["state_dict"],strict=True)
            replay[mid] = net.eval().to(device)
        if mid == "A1": ref = ck
    assert set(replay)|set(exports) == set(NAMES) and len(fingerprints)==1
    types = ref["edge_types"]
    norm = ref["norm"]
    defs = SimpleNamespace(EDGE_TYPES=types, HAS_ATTR=ref["has_attr"],
                           TYPE_ID={t:i for i,t in enumerate(types)}, F_OF_TYPE={k:len(v) for k,v in norm["emu"].items()})
    rows = []
    with torch.inference_mode():
        for i,case in enumerate(cases):
            graph = torch.load(cache/(case+".pt"), map_location="cpu", weights_only=False)
            assert graph.schema == ref["schema"] and graph.tag == case
            kept = prediction_mask(graph.conn_type, ref["drop_rules"])[:,0]
            brace = np.char.startswith(np.asarray(graph.conn_type), "bracing-")
            assert brace.any() and kept[brace].all()
            truth = graph.y[:,0].double().numpy()
            d = normalise_graph(graph, norm, defs).to(device)
            # Recompute the three unavailable exports with the archived CUDA "high" setting.
            # A second evaluation at "highest" measures sensitivity to matrix-product precision.
            predictions = {}
            for precision in ("high","highest"):
                torch.set_float32_matmul_precision(precision)
                for mid,net in replay.items():
                    est = net(d)[:,0].cpu()*norm["ysd"][0]+norm["ymu"][0]
                    delta = est.double().numpy()-truth
                    predictions[precision,mid] = (float(np.dot(delta[brace],delta[brace])),
                                                  float(np.sqrt(np.mean(delta[kept]**2))))
            for mid in replay:
                archived = checks.loc[(mid,case)]
                assert int(kept.sum()) == archived.n_U1
                sse,whole = predictions["high",mid]
                rows.append((case,mid,int(brace.sum()),sse,whole,archived.RMSE_U1,predictions["highest",mid][0]))
            if i%300==0: print("Replay",i,case,flush=True)
    for mid, file in exports.items():
        cols = ["layout","joint_type","U1_kept","U1_true","U1_pred","split_fp"]
        partial = []
        for chunk in pd.read_csv(file,usecols=cols,chunksize=200000):
            assert chunk.split_fp.eq(ref["split_fp"]).all()
            b = chunk.joint_type.str.startswith("bracing-")
            assert chunk.loc[b,"U1_kept"].eq(1).all()
            use = chunk.U1_kept.eq(1)
            delta = chunk.U1_pred.to_numpy(np.float32).astype(float)-chunk.U1_true.to_numpy(np.float32).astype(float)
            values = pd.DataFrame(dict(layout=chunk.layout, n=b.astype(int),
                                       sse=np.where(b,delta**2,0),whole_n=use.astype(int),
                                       whole_sse=np.where(use,delta**2,0)))
            partial.append(values.groupby("layout").sum())
        sums=pd.concat(partial).groupby(level=0).sum()
        assert sorted(sums.index) == cases
        for case, rec in sums.iterrows():
            archived = checks.loc[(mid,case)]
            assert rec.whole_n == archived.n_U1
            rows.append((case,mid,int(rec.n),rec.sse,np.sqrt(rec.whole_sse/rec.whole_n),archived.RMSE_U1,rec.sse))
    table = pd.DataFrame(rows,columns=["case","model","n","brace_SSE_mm2","whole_Ux_RMSE_mm",
                                       "archive_whole_Ux_RMSE_mm","sensitivity_SSE_mm2"])
    assert len(table)==5*1393 and table.groupby("case").n.nunique().eq(1).all()
    table["brace_RMSE_mm"]=np.sqrt(table.brace_SSE_mm2/table.n)
    table["sensitivity_RMSE_mm"]=np.sqrt(table.sensitivity_SSE_mm2/table.n)
    max_error=np.max(np.abs(table.whole_Ux_RMSE_mm-table.archive_whole_Ux_RMSE_mm))
    print("maximum disagreement with archived whole-scaffold RMSE, mm",max_error,flush=True)
    np.testing.assert_allclose(table.whole_Ux_RMSE_mm,table.archive_whole_Ux_RMSE_mm,rtol=.0015,atol=.0001)
    table.to_csv(out/"brace_horizontal_test_cases.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    model_rows=table.pivot(index="case",columns="model",values="brace_RMSE_mm")
    sensitivity=table.pivot(index="case",columns="model",values="sensitivity_RMSE_mm")
    pooled=table.groupby("model").agg(n=("n","sum"),sse=("brace_SSE_mm2","sum"))
    pooled["pooled_RMSE_mm"]=np.sqrt(pooled.sse/pooled.n)
    pooled["median_case_RMSE_mm"]=model_rows.median()
    pooled["best_cases"]=model_rows.idxmin(axis=1).value_counts().reindex(pooled.index,fill_value=0)
    pooled["sensitivity_pooled_RMSE_mm"]=np.sqrt(table.groupby("model").sensitivity_SSE_mm2.sum()/pooled.n)
    pooled["name"] = pooled.index.map(NAMES)
    for mid,file in exports.items():
        by_joint=pd.read_csv(file.parent/"metrics_by_joint_type.csv")
        support=by_joint[by_joint.joint_type.str.startswith("bracing-")]
        assert support.n_U1.sum()==pooled.loc[mid,"n"]
        grouped_rms=np.sqrt(np.average(support.RMSE_U1**2,weights=support.n_U1))
        np.testing.assert_allclose(grouped_rms,pooled.loc[mid,"pooled_RMSE_mm"],rtol=2e-6)
    pooled.to_csv(out/"brace_horizontal_test_summary.csv")
    comparisons=[]
    for a in model_rows:
        for b in model_rows:
            if a>=b:continue
            dif=model_rows[a]-model_rows[b]
            alt=sensitivity[a]-sensitivity[b]
            comparisons.append(dict(earlier=a,later=b,cases=len(dif),later_lower=int(dif.gt(0).sum()),
                                    equal=int(dif.eq(0).sum()),earlier_lower=int(dif.lt(0).sum()),
                                    within_0p001_mm=int(dif.abs().le(.001).sum()),
                                    later_lower_by_more_than_0p001_mm=int(dif.gt(.001).sum()),
                                    sensitivity_later_lower=int(alt.gt(0).sum()),
                                    ordering_changes_between_precisions=int((np.sign(dif)!=np.sign(alt)).sum())))
    paired=pd.DataFrame(comparisons)
    paired.to_csv(out/"brace_horizontal_test_pairs.csv",index=False)
    assert all(table.groupby("model").n.sum()==36038)
    details=dict(test_cases=len(cases),scored_brace_joint_observations_per_model=36038,
                 selection="Every native test case in the frozen forward split. Each bracing-* joint with supervised U1 counted once, including bracing-joint, bracing-corner-offset, bracing-base-offset and bracing-bracing-offset.",
                 quantity="Ux in the global X direction, millimetres. Pooled RMSE is sqrt(sum squared error across all selected joints / count). Paired comparisons use one RMSE per load case.",
                 sources={mid:("forward test_predictions.csv, rounded back to exported float32 data" if mid in exports
                               else "frozen checkpoint inference on the original cached unnormalised graphs, archived CUDA high matrix-product precision")
                          for mid in NAMES},
                 checkpoint_sha256={r["label"]:r["inference_sha256"] for r in manifest if r["task"]=="forward"},
                 split_fingerprint=ref["split_fp"],normalization_fingerprint=ref["norm_fp"],graph_schema=ref["schema"],
                 device=torch.cuda.get_device_name(0),pytorch=torch.__version__,
                 max_abs_whole_scaffold_RMSE_disagreement_mm=float(max_error),
                 sensitivity="For GNN, H and HH a second evaluation of the same weights and graphs uses CUDA highest (full float32 matrix-product precision). HHH and HHH+Phy retain their saved per-joint predictions in both comparisons. The 0.001 mm cutoff is a descriptive near-tie threshold, not a statistical test.",
                 max_case_brace_RMSE_change_with_matrix_precision_mm={
                     mid:float((sensitivity[mid]-model_rows[mid]).abs().max()) for mid in NAMES})
    (out/"brace_horizontal_provenance.json").write_text(json.dumps(details,indent=2),encoding="utf8")
    print(pooled.to_string(),paired.to_string(index=False),sep="\n",flush=True)


def controlled(edition,out):
    work=edition/"Ledger_study/data"
    with np.load(work/"fields_k00.npz") as f:
        spans=np.char.find(np.char.lower(f["member_type"]),"brac")>=0
        nodes=np.unique(f["beam_ends"][spans]); mask=np.isin(np.arange(len(f["joint_ids"])),nodes)
        np.testing.assert_array_equal(mask,np.char.startswith(f["joint_type"],"bracing-"))
        assert mask.sum()==34 and f["forward_mask"][mask,:].all()
        ranges=(pd.read_csv(edition/"data/split_accuracy.csv").query("task=='forward' and split=='test' and model=='M5'")
                .set_index("target").reindex(["Ux","Uz","Ry"]))
        scales=(ranges.FEM_max-ranges.FEM_min).to_numpy()
        local=[]
        for task,field in [("forward","forward_direct_"),("inverse","inverse_motion_")]:
            for mid,name in NAMES.items():
                delta=1000*(f[field+mid][mask,:]-f["fem_motion"][mask,:])
                rms=np.sqrt(np.mean(delta**2,axis=0))
                local.append((task,name,len(nodes),*rms,*(100*rms/scales)))
        df=pd.DataFrame(local,columns=["task","model","n","Ux_RMSE_mm","Uz_RMSE_mm","Ry_RMSE_mrad","Ux_NRMSE","Uz_NRMSE","Ry_NRMSE"])
        reported=pd.read_csv(edition/"data/spatial_loaded_lashing_and_brace.csv").query("task!='reference'")
        for ch in ["Ux","Uz","Ry"]:np.testing.assert_allclose(df[ch+"_NRMSE"],reported["brace_"+ch+"_NRMSE"],rtol=2e-6)
        df.to_csv(out/"brace_horizontal_worked.csv",index=False)
    regions=pd.read_csv(work/"ledger_metrics.csv",dtype={"span":str}).query("span=='all'").copy()
    assert len(regions)==100
    winners=[]
    for (k,task),t in regions.groupby(["k","task"]):
        for metric in ["nrmse_pct","nmae_pct","eq_loss"]+(["ei_relative_rms_pct"] if task=="inverse" else []):
            best=t.loc[t[metric].idxmin()]
            winners.append((k,task,metric,best.model,best[metric]))
    pd.DataFrame(winners,columns=["refinement","task","metric","lowest_model","lowest_score"]).to_csv(out/"ledger_refinement_winners.csv",index=False)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    for n in ("project","cache","edition","out"):cli.add_argument(n,type=Path)
    a=cli.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    controlled(a.edition,a.out)
    native(a.project.resolve(),a.cache,a.edition,a.out)
