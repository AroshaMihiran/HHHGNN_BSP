"""Check the supplementary ledger SVG against the joint fields and ledger-level errors.

Run python verify_heldout_ledger_profiles.py data output after plotting.
"""
import argparse
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np


NS = "{http://www.w3.org/2000/svg}"
CASES = (("0496_lc3","Ledger_B4","J1194","J782"),
         ("0902_lc6","Ledger_F2","J491","J491"),
         ("0306_lc7","Ledger_B2","J790","J790"),
         ("0918_lc5","Ledger_B2","J932","J932"))


def points(path):
    values = re.findall(r"[-+]?(?:\d*\.?\d+)(?:[Ee][-+]?\d+)?",path.attrib["d"])
    return np.asarray(values,float).reshape(-1,2)


def fit(x,y):
    return np.polyfit(np.asarray(x).ravel(),np.asarray(y).ravel(),deg=1)


def check(fields,output):
    doc = ET.parse(output/"heldout_ledger_profiles.svg").getroot()
    assert not doc.findall(".//"+NS+"image")
    assert doc.get("viewBox") == "0 0 465 405"
    all_joints = all_points = all_beams = 0
    for i,(name,member,loaded_joint,ledger_joint) in enumerate(CASES):
        case="layout_"+name
        with np.load(fields/f"fields_{case}.npz",allow_pickle=False) as f:
            peak = np.flatnonzero(f["joint_ids"]==loaded_joint).item()
            anchor = np.flatnonzero(f["joint_ids"]==ledger_joint).item()
            live = f["impact_z_kN"]+f["working_z_kN"]
            assert np.argmax(abs(live)) == peak
            selected = f["member_type"]==member
            edges=f["beam_ends"]
            idx=np.unique(edges[selected])
            idx=idx[np.argsort(f["xyz"][idx,0])]
            assert anchor in idx and f["forward_mask"][idx,1].all()
            if anchor != peak:
                assert any(set(link)=={anchor,peak} for link in f["link_ends"][f["link_type"]=="transom-ledger"])
            all_joints+=len(idx)

            frame=doc.find(f".//*[@id='axes_{1+3*i}']")
            group=[g for g in frame if g.get("id","").startswith("LineCollection_")]
            actual=[np.stack([points(p) for p in g.findall(NS+"path")]) for g in group]
            X,Y,Z=f["xyz"].T
            a,b=np.radians(25.),np.radians(15.)
            X=X+20*f["fem_motion"][:,0]
            Z=Z+20*f["fem_motion"][:,1]
            xy=np.column_stack((X*np.cos(a)-Y*np.sin(a),
                                -(X*np.sin(a)+Y*np.cos(a))*np.sin(b)-Z*np.cos(b)))
            cal=[fit(xy[edges[selected],j],actual[-1][:,:,j]) for j in range(2)]
            np.testing.assert_allclose(cal[0][0],cal[1][0],atol=5.e-6)
            printed=np.stack([np.polyval(cal[j],xy[:,j]) for j in range(2)],axis=-1)
            front=(Y[edges]==Y.min()).all(axis=1)
            for strokes,mask in zip(actual,(~front&~selected,front&~selected,selected)):
                np.testing.assert_allclose(strokes,printed[edges[mask]],atol=2.e-6,rtol=0)
                all_beams+=len(strokes)
            head=points(list(frame)[-1].find(NS+"path"))[0]
            tail=points(list(frame)[-2].find(NS+"path"))[-1]
            np.testing.assert_allclose(head,printed[peak],atol=2.e-6,rtol=0)
            np.testing.assert_allclose(tail-head,[0.,7.5*live[peak]],atol=2.e-6,rtol=0)

            for j,task in enumerate(("forward","inverse")):
                truth = f['fem_motion'][idx,1].astype(np.float64)
                mse = {model: np.mean((f[f'{task}_motion_{model}'][idx,1].astype(np.float64)-truth)**2)
                       for model in ('A1','A7')}
                axis=doc.find(f".//*[@id='axes_{2+3*i+j}']")
                axes=[g for g in axis if g.get("id","").startswith("matplotlib.axis_")]
                xticks=[float(t.find(".//"+NS+"use").attrib["x"]) for t in axes[0]]
                xt=fit(xticks,[0,4,8,12])
                yticks=[points(t.find(".//"+NS+"path"))[0,1] for t in axes[1]]
                if task=="forward":
                    labels=[float(t.find(".//"+NS+"text").text.replace("−","-")) for t in axes[1]]
                    trusted_ticks=yticks
                else:
                    np.testing.assert_array_equal(yticks,trusted_ticks)
                yt=fit(yticks,labels)
                for m in ("FEM","A1","A7"):
                    node=doc.find(f".//*[@id='{case}_{task}_{m}']")
                    curve=node.find(NS+"path")
                    if m in mse:
                        stroke=re.search(r'stroke-width:\s*([\d.]+)',curve.attrib['style'])
                        width=float(stroke[1]) if stroke else 1.
                        expected= {'A1':1.10,'A7':1.25}[m]
                        assert np.isclose(width,expected), (case,task,m,width,expected)
                    xyplot=points(curve)
                    np.testing.assert_allclose(np.polyval(xt,xyplot[:,0]),f["xyz"][idx,0],atol=5.e-6,rtol=0)
                    key="fem_motion" if m=="FEM" else f"{task}_motion_{m}"
                    np.testing.assert_allclose(np.polyval(yt,xyplot[:,1]),1000.*f[key][idx,1],atol=1.e-5,rtol=0)
                    all_points+=len(xyplot)
                marker=doc.find(f".//*[@id='{case}_{task}_load']").find(".//"+NS+"use")
                np.testing.assert_allclose(np.polyval(xt,float(marker.get("x"))),f["xyz"][anchor,0],atol=2.e-6)
                np.testing.assert_allclose(np.polyval(yt,float(marker.get("y"))),1000*f["fem_motion"][anchor,1],atol=2.e-6)
    print(f"Verified {all_joints} ledger joints, {all_points} plotted profile coordinates, "
          f"{all_beams} projected FEM elements, four signed force arrows and eight FEM load markers.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fields",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    check(args.fields,args.output)
