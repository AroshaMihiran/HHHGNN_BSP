"""Select four load cases on distinct layouts held out of both training tasks.

Run: python select_examples.py MANUSCRIPT_DATA DATASET OUTPUT_DIRECTORY
The six NRMSE components are joined from the published case-level evaluations.
The score is the mean of the two task means of within-candidate percentile ranks
(ascending error). Ties use average ranks; the load case ID breaks selection ties.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

RESPONSES = ("Ux", "Uz", "Ry")
PROPERTIES = ("EI", "KUz", "Sz")
TARGETS = RESPONSES + PROPERTIES

def loads(directory):
    joints = pd.read_csv(directory / "Joint_coordinate_FEM.csv")
    working = joints.working_load_kN.fillna(0)
    impact = joints.impact_load_kN.fillna(0)
    live = working + impact
    assert (working.ge(0) & impact.ge(0)).all()
    ground = joints.Z.abs().lt(1e-6) | joints.Connection_Type.eq("bracing-base-offset")
    restrained = ground | (joints.has_putlog.eq(1) & joints.restrain_U3.fillna(0).eq(1))
    panel_file = directory / "Panel.csv"
    panels = pd.read_csv(panel_file) if panel_file.exists() and panel_file.stat().st_size > 3 else pd.DataFrame()
    return dict(working_kN=working.sum(),impact_kN=impact.sum(),max_nodal_live_kN=live.max(),
                live_sites=int(live.gt(0).sum()),working_sites=int(working.gt(0).sum()),
                impact_sites=int(impact.gt(0).sum()),restrained_live_sites=int((live.gt(0) & restrained).sum()),
                active_panels=int(panels.Loading_kN_per_m2.fillna(0).ne(0).sum()) if len(panels) else 0)

def main(data, dataset, output):
    splits = pd.read_csv(data / "scaffold_case_splits.csv")
    cases = splits.loc[splits.forward_split.eq("test") & splits.inverse_split.eq("test"), "layout"]
    source = pd.concat([pd.read_csv(data / "normalized_native_cases.csv.gz"),
                        pd.read_csv(data / "vertical_spring_case_errors.csv.gz")],ignore_index=True)
    meta = pd.DataFrame([dict(case=c,geometry=c.rsplit("_lc",1)[0], **loads(dataset/c))
                         for c in sorted(cases)]).set_index("case")
    assert len(meta)==120 and meta.geometry.nunique()==13
    meta["eligible"] = meta.live_sites.gt(0) & meta.restrained_live_sites.eq(0) & meta.geometry.ne("layout_0789")
    scores=source[source.component.isin(TARGETS) & source.model.eq("M7")]
    assert all((g.case.nunique()==len(g)) for _,g in scores.groupby("component"))
    for target in TARGETS:
        single=scores[scores.component==target].set_index("case").value.sort_index()
        assert len(single) == (1393 if target in RESPONSES else 1418)
        meta[target]=single.loc[meta.index]
        meta[target+"_test_percentile"]=single.rank(pct=True,method="average").loc[meta.index]*100
        meta.loc[meta.eligible,target+"_rank_pct"]=meta.loc[meta.eligible,target].rank(pct=True,method="average")*100
    for name,items in [("forward",RESPONSES),("inverse",PROPERTIES)]:
        meta[name+"_mean_percentile"]=meta[[c+"_rank_pct" for c in items]].mean(axis=1)
    meta["score"]=meta[["forward_mean_percentile","inverse_mean_percentile"]].mean(axis=1)
    ordered=meta[meta.eligible].reset_index().sort_values(["score","case"])
    selected=ordered.drop_duplicates("geometry").head(4)
    meta["selected"]=meta.index.isin(selected.case)
    output.mkdir(parents=True,exist_ok=True)
    meta.sort_values(["score","case"]).to_csv(output/"case_selection.csv")
    selected.to_csv(output/"selected_cases.csv",index=False)
    comparison=[]
    for (task,model,target),group in source.loc[source.model.isin(["M1","M7"])].groupby(["task","model","component"]):
        if target not in TARGETS and target!="EQ":
            continue
        values=group.set_index("case").value
        quantiles=values.quantile([.05,.50,.95])
        for case in selected.case:
            value=values.loc[case]
            comparison.append(dict(case=case,model=model,task=task,target=target,value=value,
                                   test_cases=len(values),test_p05=quantiles.loc[.05],
                                   test_median=quantiles.loc[.50],test_p95=quantiles.loc[.95],
                                   test_percentile=100*values.le(value).mean()))
    pd.DataFrame(comparison).to_csv(output/"case_test_context.csv",index=False)
    print(meta.groupby("eligible").size())
    print(selected[["case","live_sites","working_kN","impact_kN","active_panels","score",*TARGETS]].to_string(index=False))

if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for arg in ("data","dataset","output"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    main(args.data,args.dataset,args.output)

