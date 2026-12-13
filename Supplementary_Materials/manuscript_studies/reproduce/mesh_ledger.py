"""Nested refinement of front ledger 5, layout 0789, under one point load and gravity.

Set BSP_MODEL_WORKSPACE to the v25 project directory if running outside v25/tmp.
variant(k) returns the joint, beam and spring DataFrames consumed by the two model
pipelines and a geometry/force audit. Native beam segments are never merged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd


WORKSPACE = Path(os.environ.get("BSP_MODEL_WORKSPACE", Path(__file__).resolve().parents[2]))
CASE = "layout_0789_lc5"
PACKAGED_SOURCE = Path(__file__).resolve().parents[1] / "Ledger_study/geometry/source_layout"
DATASET = Path(os.environ.get("BSP_DATASET_DIR", PACKAGED_SOURCE if (PACKAGED_SOURCE/CASE).is_dir() else WORKSPACE.parent/"DATASET"))
LEDGER = "Ledger_F5"
LOAD_JOINT = "J1069"
LEDGER_JOINT = "J497"
TRANSOM_LINK = "L371"
LASHING = "L29"
STANDARD_JOINT = "J77"
LIVE = ["working_load_kN", "impact_load_kN", "wind_load_kN"]
XYZ = ["X", "Y", "Z"]
ENDS = ["Start_Joint_ID", "End_Joint_ID"]
INPUT = ["Joint_coordinate_FEM", "Joint_coordinate_API", "Joint_coordinate", "Member", "Link", "Panel"]


@lru_cache(maxsize=1)
def source():
    root = DATASET / CASE
    return {name: pd.read_csv(root / (name + ".csv"), float_precision="round_trip") for name in INPUT}


def physical_weights(joints, members):
    loc = joints.set_index("Joint_ID")[XYZ]
    a = loc.loc[members.Start_Joint_ID].to_numpy()
    b = loc.loc[members.End_Joint_ID].to_numpy()
    length = np.linalg.norm(a-b, axis=1)
    d = members.Diameter_mm.to_numpy() * .001
    t = members.Thickness_mm.to_numpy() * .001
    assert np.all(length > 0) and np.all((0 < 2*t) & (2*t < d))
    half = np.pi / 8 * (d**2 - (d-2*t)**2) * members.Density_kN_per_m3.to_numpy() * length
    lumped = pd.Series(0., index=loc.index)
    np.add.at(lumped.to_numpy(), loc.index.get_indexer(members.Start_Joint_ID), half)
    np.add.at(lumped.to_numpy(), loc.index.get_indexer(members.End_Joint_ID), half)
    return lumped, length


def controlled(j):
    out = j.copy(deep=True)
    out[LIVE] = 0.
    out.loc[out.Joint_ID.eq(LOAD_JOINT), "working_load_kN"] = 1.
    assert out.Joint_ID.eq(LOAD_JOINT).sum() == 1
    return out


def _tables(k):
    if not isinstance(k, (int, np.integer)) or not 0 <= k <= 9:
        raise ValueError("k must be an integer from 0 to 9")
    raw = source()
    tables = {n: controlled(raw[n]) for n in INPUT[:3]}
    native = raw["Member"]
    roots = native[native.Member_Type.eq(LEDGER)].copy()
    native_joint_ids = set(raw["Joint_coordinate_FEM"].Joint_ID)
    by_span = {int(bay): g.Member_ID.tolist() for bay, g in roots.groupby("Segment_Column")}
    assert len(roots) == 40 and list(by_span) == list(range(1,10))
    ends = roots.set_index("Member_ID")[ENDS]
    xyz = raw["Joint_coordinate_FEM"].set_index("Joint_ID")[XYZ]
    native_midpoint = (xyz.loc[roots.Start_Joint_ID].to_numpy() + xyz.loc[roots.End_Joint_ID].to_numpy()) * .5
    sorted_roots = dict(zip(roots.Member_ID, native_midpoint[:, 0]))
    for ids in by_span.values():
        ids.sort(key=sorted_roots.__getitem__)
        assert all(ends.loc[a,ENDS[1]] == ends.loc[b,ENDS[0]] for a,b in zip(ids, ids[1:]))
    load = raw["Link"][raw["Link"].Link_ID.eq(LASHING)].iloc[0]
    assert (load.Link_Type,load.Original_Joint_ID,load.Offset_Joint_ID) == ("stand-ledger", STANDARD_JOINT, LEDGER_JOINT)
    assert load.KUz_kN_per_m > 0 and ends.loc[by_span[4][-1], ENDS[1]] == ends.loc[by_span[5][0], ENDS[0]] == LEDGER_JOINT
    tie = raw["Link"].set_index("Link_ID").loc[TRANSOM_LINK]
    assert (tie.Link_Type, tie.Original_Joint_ID, tie.Offset_Joint_ID) == ("transom-ledger", LEDGER_JOINT, LOAD_JOINT)
    assert tie.KUz_kN_per_m == -1.0
    assert raw["Joint_coordinate_FEM"].set_index("Joint_ID").loc[LOAD_JOINT,"Connection_Type"]=="transom-ledger-offset"
    assert (xyz.loc[LEDGER_JOINT]==xyz.loc[LOAD_JOINT]).all()
    assert LOAD_JOINT in native[native.Member_Type.eq("Transom")][ENDS].to_numpy().ravel()
    assert LOAD_JOINT not in roots[ENDS].to_numpy().ravel()
    joint_tables = {n: f.set_index("Joint_ID").to_dict(orient="index") for n, f in tables.items()}
    jnum = max(int(s[1:]) for s in native_joint_ids) + 1
    mnum = max(int(s[1:]) for s in native.Member_ID) + 1
    segments = native.set_index("Member_ID").to_dict(orient="index")
    ancestor = {s:s for s in roots.Member_ID}
    active = {bay:list(ids) for bay,ids in by_span.items()}
    inserted = []
    for step in range(1,k+1):
        for bay,chain in active.items():
            # Bisect the longest current FEM segment. Equal lengths to 1 pm
            # tie towards the left end. Each step retains every previous joint.
            positions = joint_tables["Joint_coordinate_FEM"]
            def length(mid):
                a,b = (positions[segments[mid][key]] for key in ENDS)
                return round(float(np.linalg.norm([b[c]-a[c] for c in XYZ])),12)
            parent = max(chain,key=length)
            old = segments[parent]
            a,b = old[ENDS[0]],old[ENDS[1]]
            new_joint,new_member = f"J{jnum}",f"M{mnum}"
            jnum+=1
            mnum+=1
            for name,tab in joint_tables.items():
                # The coordinates used to generate weights and those used for the
                # aligned FEM stiffness are interpolated independently.
                row = {field:np.nan for field in tab[a]}
                for c in XYZ:
                    row[c] = .5*(tab[a][c]+tab[b][c])
                row.update(Connection_Type="ledger-joint", has_putlog=0, restrain_U1=0, restrain_U2=0, restrain_U3=0,
                           working_load_kN=0.,impact_load_kN=0.,wind_load_kN=0.,self_weight_kN=0.)
                tab[new_joint]=row
            segments[new_member] = dict(old,Start_Joint_ID=new_joint)
            segments[parent] = dict(old,End_Joint_ID=new_joint)
            ancestor[new_member] = ancestor[parent]
            chain.insert(chain.index(parent)+1,new_member)
            inserted.append(dict(step=step,bay=bay,mother=ancestor[parent],joint=new_joint,
                                 left_child=parent,right_child=new_member))
    # Return native row ordering for the original member IDs, followed by children.
    members=pd.DataFrame.from_dict(segments,orient="index").rename_axis("Member_ID").reset_index()[native.columns]
    out = {n:pd.DataFrame.from_dict(tab,orient="index").rename_axis("Joint_ID").reset_index()[raw[n].columns] for n,tab in joint_tables.items()}
    links=raw["Link"].copy()
    panels=raw["Panel"].copy()
    panels["Loading_kN_per_m2"]=0.
    g0,_ = physical_weights(raw["Joint_coordinate_API"],native)
    g1,lengths = physical_weights(out["Joint_coordinate_API"],members)
    saved=raw["Joint_coordinate_API"].set_index("Joint_ID").self_weight_kN
    correction=saved-g0
    assert correction.abs().max()<.5001e-6
    final=g1+correction.reindex(g1.index,fill_value=0.)
    if k==0:
        np.testing.assert_allclose(final,saved,atol=1e-16,rtol=0.)
        final=saved.copy()
    for name,frame in out.items():
        frame["self_weight_kN"]=frame.Joint_ID.map(final)
        assert frame.self_weight_kN.min()>=0.
        assert np.array_equal(frame[LIVE].sum(axis=0).to_numpy(), [1.,0.,0.])
        equal=frame[frame.Joint_ID.isin(native_joint_ids)].set_index("Joint_ID")
        orig=raw[name].set_index("Joint_ID")
        pd.testing.assert_frame_equal(equal[XYZ],orig[XYZ],check_exact=True)
        assert set(frame.Joint_ID)==set(final.index)
    api_xyz=out["Joint_coordinate_API"].set_index("Joint_ID")[XYZ]
    m1=api_xyz.mul(final,axis=0).sum().to_numpy()
    m0=raw["Joint_coordinate_API"].set_index("Joint_ID")[XYZ].mul(saved,axis=0).sum().to_numpy()
    weight_delta=abs(final.sum()-saved.sum())
    moment_delta=np.abs(m1-m0)
    assert weight_delta<1e-12 and moment_delta.max()<1e-10
    masked=members.Member_Type.eq(LEDGER)
    pd.testing.assert_frame_equal(members[~masked].reset_index(drop=True),native[~native.Member_Type.eq(LEDGER)].reset_index(drop=True),check_exact=True)
    propcols=[c for c in native if c not in ["Member_ID",*ENDS]]
    for _,row in members.loc[masked].iterrows():
        assert all(row[c]==segments[ancestor[row.Member_ID]][c] for c in propcols)
    span_counts = {i:len(chain) for i,chain in active.items()}
    assert all(span_counts[i]==len(by_span[i])+k for i in by_span)
    assert len(members)==len(native)+9*k and len(final)==len(saved)+9*k
    assert len(links)==499 and np.all(panels.Loading_kN_per_m2.eq(0)) and panels.shape==raw["Panel"].shape
    bay_joints={bay:[segments[chain[0]][ENDS[0]],*[segments[mid][ENDS[1]] for mid in chain]] for bay,chain in active.items()}
    original_bay_joints={bay:[ends.loc[ids[0],ENDS[0]],*[ends.loc[mid,ENDS[1]] for mid in ids]] for bay,ids in by_span.items()}
    for bay,jids in bay_joints.items():
        assert len(jids)==len(set(jids)) and np.all(np.diff(api_xyz.loc[jids,"X"].to_numpy())>0)
        assert set(original_bay_joints[bay]) <= set(jids)
    lj=out["Joint_coordinate_FEM"].set_index("Joint_ID").loc[LOAD_JOINT]
    info=dict(case=CASE,k=int(k),ledger=LEDGER,ledger_id=LEDGER,
              load_joint=LOAD_JOINT,load_joint_id=LOAD_JOINT,lashing=LASHING,standard_joint=STANDARD_JOINT,
              ledger_joint=LEDGER_JOINT,transom_lashing=TRANSOM_LINK,
              point_kN=1.,gravity_kN=float(final.sum()),ledger_elements=int(masked.sum()),
              gravity_change_kN=float(weight_delta),gravity_first_moments_drift_kNm=moment_delta.tolist(),
              load_xyz=[float(lj[c]) for c in XYZ],total_vertical_load_kN=float(final.sum()+1),
              weight_source_rounding_kN=float(correction.abs().max()),
              n_joints=len(final),n_members=len(members),n_links=len(links),n_panels=len(panels),
              span_counts=span_counts,span_members=active,span_joints=bay_joints,
              native_span_joints=original_bay_joints,parent_member=ancestor,split_history=inserted)
    return {**out,"Member":members,"Link":links,"Panel":panels},info


def variant(k):
    tables,info=_tables(k)
    return tables["Joint_coordinate_FEM"],tables["Member"],tables["Link"],info


def export(k,directory):
    tables,info=_tables(k)
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    for name,frame in tables.items():
        frame.to_csv(directory/(name+".csv"),index=False)
    (directory/"geometry.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--export-meshes",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    audit=[]
    span_rows=[]
    for k in range(10):
        info=export(k,args.output/"meshes"/f"k{k:02d}") if args.export_meshes else variant(k)[-1]
        audit.append({name:value for name,value in info.items() if not isinstance(value,(dict,list))})
        for bay,n in info["span_counts"].items():
            js=info["native_span_joints"][bay]
            span_rows.append(dict(k=k,bay=bay,n_native=len(js)-1,n_current=n,
                                  start=js[0],end=js[-1],physical_weight_drift_kN=info["gravity_change_kN"],
                                  maximum_moment_drift_kNm=max(info["gravity_first_moments_drift_kNm"])))
    pd.DataFrame(audit).to_csv(args.output/"geometry_audit.csv",index=False)
    pd.DataFrame(span_rows).to_csv(args.output/"span_meshes.csv",index=False)
    check={name:hashlib.sha256((DATASET/CASE/(name+".csv")).read_bytes()).hexdigest() for name in INPUT}
    (args.output/"source_checksums.json").write_text(json.dumps(check,indent=2),encoding="utf-8")
    print("Verified ten mesh states of",LEDGER,"from",audit[0]["ledger_elements"],"to",audit[-1]["ledger_elements"],"elements.")


if __name__=="__main__":
    main()
