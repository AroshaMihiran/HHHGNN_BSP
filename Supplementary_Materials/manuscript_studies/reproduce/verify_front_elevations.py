"""Check editable vector paths and table cells against the archived native FEM/model fields.

python verify_front_elevations.py EDITION_DIRECTORY FIGURES_DIRECTORY
"""
from argparse import ArgumentParser
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd


SVG = "{http://www.w3.org/2000/svg}"
NUMBER = r"[-+]?(?:[0-9]*\.[0-9]+|[0-9]+)(?:e[-+]?[0-9]+)?"
MODELS = ["reference", "A1", "A3", "A4", "A5", "A7"]


def paths(group):
    return np.array([np.array(re.findall(NUMBER, line.get("d")), dtype=float).reshape(-1, 2)
                     for line in group.findall(SVG+"path")])


def coordinates(xyz, motion):
    # Use an explicit camera matrix independently from the plotting function.
    az, el = np.deg2rad([25., 15.])
    screen = np.array([[np.cos(az), -np.sin(az), 0.],
                       [np.sin(az)*np.sin(el), np.cos(az)*np.sin(el), np.cos(el)]])
    positions = xyz.copy()
    positions[:, [0, 2]] += 20.*motion[:, :2]
    return positions @ screen.T


def transform(affine, array):
    return array @ affine[:2] + affine[2]


def parse_points(text, native, split, task, model, idx, marker):
    truth = native["fem_motion"]
    motion = truth if model=="reference" else native[task+"_motion_"+model]
    cols = (["Ux", "Uz", "Ry"] if task == "forward" else ["Ux", "Uz", "Ry", "EI", "KUz", "Sz"])
    sag = f"{-1000*motion[marker,1]:.2f}"
    sag_y = 262.017969 + 10.6*idx
    row = {round(float(t.get("x"))): t.text for t in text if t.get("y")
           and abs(float(t.get("y"))-sag_y)<.5 and t.get("x")}
    assert row[94] == sag
    if model=="reference":
        return 1
    numbers = []
    for j, name in enumerate(cols):
        if j<3:
            mask = native["forward_mask"][:, j]
            err = (motion[mask,j] - truth[mask,j])*1000.
            scale = split.loc[("forward",name)]
        else:
            kind = ("beam", "link", "force")[j-3]
            mask = native[kind+"_mask"][:,1]
            err = native["inverse_"+kind+"_"+model][mask,1] - native["fem_"+kind][mask,1]
            scale = split.loc[("inverse",name)]
        nrmse = 100*np.sqrt(np.mean(err**2))/scale
        numbers.append(format(nrmse, ".2f" if name in ("EI","KUz") else ".3f"))
    xs = np.linspace(200,372,3) if task=="forward" else np.linspace(164,406,6)
    assert [row[round(x)] for x in xs]==numbers
    groups = (["forward_rho"] if task=="forward" else ["inverse_node_rho","inverse_group_rho"])
    rho = np.concatenate([native[g+"_"+model] for g in groups],axis=0).astype(float)
    eq = np.nansum(np.nanmean(rho**2,axis=0))
    coef, exp = format(eq, ".2e").split("e")
    displayed = "".join(coef+"×10"+str(int(exp))).replace("-","−")
    eq_elements = [t for t in text if t.find(SVG+"tspan") is not None]
    assert any("".join("".join(t.itertext()).split())==displayed for t in eq_elements)
    return len(numbers)+2


def check(edition, figures):
    with np.load(edition/"Ledger_study/data/fields_k00.npz") as native:
        split = pd.read_csv(edition/"data/split_accuracy.csv")
        test = split.query("model=='M1' and split=='test'").set_index(["task","target"])
        widths = test.FEM_max-test.FEM_min
        xyz, ref_motion = native["xyz"], native["fem_motion"]
        ref = coordinates(xyz, ref_motion)
        beams, links = native["beam_ends"], native["link_ends"]
        load=np.flatnonzero(native["working_load"])
        assert native["joint_ids"][load].tolist()==["J1069"] and native["working_load"][load].item()==1.
        with np.load(edition/"data/scaffold_example_fields.npz") as f:
            for task in ["forward","inverse"]:
                np.testing.assert_array_equal(f[task+"_points"],load)
        layers = xyz[beams,1]
        assert (np.sum(np.all(layers == 0., axis=1)), np.sum(np.all(layers == .9, axis=1)),
                np.sum(layers[:,0] != layers[:,1]), len(links)) == (506,474,188,499)
        mask = native["forward_mask"]
        scales = np.sqrt(np.nanmean(np.where(mask, ref_motion**2, np.nan),axis=0))
        count_values, count_links, count_beams, count_segments = 0,0,0,0
        for task in ("forward","inverse"):
            root = ET.parse(figures/f"scaffold_hierarchy_{task}.svg").getroot()
            groups = {g.get("id"):g for g in root.iter(SVG+"g")}
            text = list(root.iter(SVG+"text"))
            assert "13 × 0.9 × 9.5 m" not in {t.text for t in text}
            assert not any("3D view" in (t.text or "") for t in text)
            assert any("Combined" in "".join("".join(t.itertext()).split()) for t in text)
            marker = np.flatnonzero(native["joint_ids"]==("J1361" if task=="forward" else "J497")).item()
            for i, model in enumerate(MODELS):
                prefix = task+"_"+model
                motion = ref_motion if model=="reference" else native[task+"_motion_"+model]
                pose = coordinates(xyz, motion)
                drawn = paths(groups[prefix+"_reference"])
                A = ref[beams].reshape(-1,2)
                affine = np.linalg.lstsq(np.column_stack((A,np.ones(len(A)))),drawn.reshape(-1,2),rcond=None)[0]
                np.testing.assert_allclose(affine[:2], [[affine[0,0],0],[0,-affine[0,0]]], atol=1e-6)
                np.testing.assert_allclose(transform(affine,ref[beams]),drawn,rtol=0,atol=1.2e-6)
                np.testing.assert_allclose(transform(affine,pose[links]),paths(groups[prefix+"_links"]),rtol=0,atol=1.2e-6)
                marker_shape = paths(groups[prefix+"_joint_marker"])[0]
                centre = (marker_shape.min(axis=0) + marker_shape.max(axis=0))/2
                np.testing.assert_allclose(centre, transform(affine,pose[marker]), rtol=0, atol=1.2e-6)
                clip = groups[prefix+"_reference"].find(SVG+"path").get("clip-path")[5:-1]
                bounds = root.find(".//*[@id='"+clip+"']/"+SVG+"rect")
                corner = np.array([float(bounds.get(key)) for key in ("x", "y")])
                extent = np.array([float(bounds.get(key)) for key in ("width", "height")])
                projected = transform(affine, pose)
                # Leave at least one half-stroke inside the data viewport on every side.
                assert np.all(projected.min(axis=0) > corner + .5)
                assert np.all(projected.max(axis=0) < corner + extent - .5)
                count_links += len(links)
                count_beams += len(beams)
                count_values += parse_points(text,native,widths,task,model,i,marker)
                if model=="reference":
                    continue
                e2 = np.where(mask, ((motion-ref_motion)/scales)**2,np.nan)
                e = np.full(len(e2), np.nan)
                np.divide(np.nansum(e2,axis=1), mask.sum(axis=1),out=e,where=mask.any(axis=1))
                scores = 100*np.sqrt(e)
                ok = np.isfinite(scores[beams]).all(axis=1)
                eligible = beams[ok]
                missing = paths(groups[prefix+"_unscored"])
                np.testing.assert_allclose(transform(affine, pose[beams[~ok]]), missing, rtol=0, atol=1.2e-6)
                capped = np.sqrt(np.clip(scores[eligible]/100,0,1))
                divisions = np.clip(np.ceil(np.abs(capped[:,0]-capped[:,1])*30),1,16).astype(int)
                for n in np.unique(divisions):
                    members = eligible[divisions==n]
                    frac = np.linspace(0,1,n+1)[None,:,None]
                    shapes = [xy[members[:,0],None] + frac*(xy[members[:,1],None]-xy[members[:,0],None])
                              for xy in (pose,ref)]
                    p,r = shapes
                    seg = np.stack([p[:,:-1],p[:,1:]],axis=2).reshape(-1,2,2)
                    gap = np.stack([r[:,:-1],r[:,1:],p[:,1:],p[:,:-1]],axis=2).reshape(-1,4,2)
                    got = paths(groups[prefix+"_motion_"+str(n)])
                    fill = paths(groups[prefix+"_gap_"+str(n)])
                    np.testing.assert_allclose(transform(affine,seg),got,rtol=0,atol=1.2e-6)
                    np.testing.assert_allclose(transform(affine,gap),fill[:,:4],rtol=0,atol=1.2e-6)
                    count_segments += len(got)
        print(f"Verified {count_beams} FEM beam traces, {count_links} response-link traces, "
              f"{count_segments} coloured centreline segments and matching error fills, and {count_values} table entries.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("edition",type=Path)
    parser.add_argument("figures",type=Path)
    args=parser.parse_args()
    check(args.edition,args.figures)
