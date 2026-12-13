"""Verify overview geometry, the deformed field, signed profiles and three property maps against the native FEM CSVs.

Run with arguments NATIVE_MESH_DIR and VECTOR_FIGURES_DIR.
"""
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse
import re
import numpy as np
import pandas as pd

SVG = "{http://www.w3.org/2000/svg}"
NUMBER = r"[-+]?(?:\d*\.?\d+)(?:[eE][-+]?\d+)?"

def points(poly):
    return np.asarray([float(x) for x in re.findall(NUMBER, poly.attrib["points"])]).reshape(-1, 2)

def geometry(groups, color):
    return np.asarray([points(poly) for group in groups if group.get("stroke") == color
                       for poly in group.findall(SVG + "polyline")])

def fit_camera(real, printed):
    real = np.asarray(real).reshape(-1, 2)
    printed = np.asarray(printed).reshape(-1, 2)
    assert real.shape == printed.shape
    scale = []
    offset = []
    for axis in range(2):
        a, b = np.polyfit(real[:, axis], printed[:, axis], 1)
        scale.append(a)
        offset.append(b)
    np.testing.assert_allclose(real * scale + offset, printed, atol=.0014, rtol=0)
    assert abs(scale[0] + scale[1]) < .00002
    return np.array(scale), np.array(offset)

def verify(mesh, figure, magnification=20):
    joints = pd.read_csv(mesh / "Joint_coordinate_FEM.csv").set_index("Joint_ID")
    beam = pd.read_csv(mesh / "Member.csv")
    field = pd.read_csv(mesh / "Joint_results_FEM.csv").query("Load_Case=='COMBO_SW_IL_WL'").set_index("Joint_ID").loc[joints.index]
    loaded = joints.index[joints.working_load_kN.gt(0)]
    assert loaded.tolist() == ["J1069"] and joints.loc["J1069", "working_load_kN"] == 1
    assert abs(joints.self_weight_kN.sum()-3.723613) < 1e-7 and not joints.impact_load_kN.any()
    xyz = joints[["X", "Y", "Z"]].to_numpy()
    movement = field[["Disp_U1_m", "Disp_U2_m", "Disp_U3_m"]].to_numpy()
    uz = 1000 * movement[:, 2]
    az, el = np.radians([25., 15.])
    camera = np.array([[np.cos(az), np.sin(az)*np.sin(el)],
                       [-np.sin(az), np.cos(az)*np.sin(el)], [0., np.cos(el)]])
    ref = xyz @ camera
    deformed = (xyz + magnification * movement) @ camera
    endpoints = np.asarray([joints.index.get_indexer(beam[key]) for key in ["Start_Joint_ID", "End_Joint_ID"]]).T
    front = (xyz[:, 1] == 0)[endpoints].all(axis=1)
    rear = (xyz[:, 1] == .9)[endpoints].all(axis=1)
    assert len(beam) == 1168 and front.sum() == 506 and rear.sum() == 474
    assert joints.index[uz.argmin()] == "J1361"
    assert abs(uz.min() + 48.5201146) < 1e-5

    source = figure / "Figure_7_worked_scaffold_case.svg"
    if not source.exists():
        source = figure / "worked_scaffold_case.svg"
    vector = ET.parse(source)
    assert "1 kN at J1069" in "".join(vector.getroot().itertext())
    groups = list(vector.iter(SVG+"g"))
    all_lines = [points(poly) for g in groups for poly in g.findall(SVG+"polyline")]
    assert not list(vector.iter(SVG+"image"))
    for indices, colour in [(front, "#404f54"), (rear, "#a3adb0"), (~front & ~rear, "#9eabab")]:
        fit_camera(ref[endpoints[indices]], geometry(groups, colour))
    scale, offset = fit_camera(ref[endpoints], geometry(groups, "#a6b0b0"))
    curves = [(group.attrib.get("stroke-width"), group.attrib.get("stroke"), points(poly))
              for group in groups for poly in group.findall(SVG+"polyline")]
    color_grid = np.linspace(uz.min(), uz.max(), 120)
    response_palette = np.column_stack([np.interp(color_grid, [uz.min(),-24,0,uz.max()], channel)
                                        for channel in np.array([[.11,.26,.34],[.29,.50,.53],
                                                                 [.55,.63,.63],[.70,.42,.22]]).T])
    for mask, width in [(front,"1.10667"), (rear,"0.866667"), (~front & ~rear,"0.733333")]:
        native = deformed[endpoints[mask]] * scale + offset
        fraction = np.arange(8)[None, :, None]/8
        interval = (native[:,1,None]-native[:,0,None])/8
        start = native[:,0,None] + (native[:,1,None]-native[:,0,None])*fraction
        expected = np.concatenate([start, start+interval], axis=-1).reshape(-1,4)
        values = uz[endpoints[mask]]
        midpoint = values[:,0,None]+(values[:,1,None]-values[:,0,None])*(np.arange(8)+.5)/8
        rgb = colour_at(midpoint.reshape(-1), uz, response_palette)
        strokes = [(tone, xy) for wd,tone,xy in curves if wd==width and tone!="#383b40" and xy.shape==(2,2)
                   and xy[:,1].max()<307 and xy[:,0].min()>350]
        check_members(expected, rgb, strokes)
    ledger = np.unique(endpoints[beam.Member_Type.eq("Ledger_F5")])
    ledger = ledger[np.argsort(xyz[ledger, 0])]
    x = xyz[ledger, 0]
    assert len(x) == 41
    profiles = [poly for poly in all_lines if len(poly) == 41]
    data = [1e6*movement[ledger, 0], uz[ledger], 1000*field.Rot_R2_rad.iloc[ledger].to_numpy()]
    ylims = [(36.10, 36.55), (-24, 4), (-22, 22)]
    assert len(profiles) == len(data)
    for curve, values, (ymin,ymax) in zip(profiles, data, ylims):
        x0, x1 = curve[0, 0], curve[-1, 0]
        y0, y1 = next((poly[0,1], poly[-1,1]) for poly in all_lines
                      if len(poly)==2 and np.allclose(poly[:,0],x0) and poly[0,1]-poly[-1,1] > 50
                      and 380 < poly[-1,1] < 410)
        np.testing.assert_allclose((curve[:,0]-x0)*13/(x1-x0), x, atol=.0001)
        np.testing.assert_allclose((curve[:,1]-y0)*(ymax-ymin)/(y1-y0)+ymin, values, atol=.001)
    anchors=[[[.80,.84,.81],[.55,.69,.65],[.21,.43,.44],[.07,.20,.24]],
             [[.87,.84,.77],[.72,.62,.48],[.53,.37,.22],[.28,.18,.12]],
             [[.83,.86,.88],[.62,.69,.76],[.32,.42,.54],[.14,.22,.32]]]
    for i, values in enumerate([beam.Elastic_Modulus_MPa/1000, beam.Diameter_mm, beam.Thickness_mm]):
        cmap = np.column_stack([np.interp(np.linspace(0,1,96), [0,.28,.65,1], channel)
                                for channel in np.array(anchors[i]).T])
        left = i*238
        strokes = [(tone,xy) for wd,tone,xy in curves if wd=="1.38667" and xy.shape==(2,2)
                   and xy[:,1].min()>535 and left < xy[:,0].mean() < left+238]
        native = ref[endpoints].reshape(-1,2)
        printed = np.stack([line for tone,line in strokes]).reshape(-1,2)
        scale = np.ptp(printed,axis=0) / np.ptp(native,axis=0) * [1,-1]
        assert abs(scale[0]+scale[1])<.0003
        shift = printed.min(axis=0) - (native*scale).min(axis=0)
        expected = (ref[endpoints]*scale+shift).reshape(-1,4)
        rgb = colour_at(values.to_numpy(), values.to_numpy(), cmap)
        check_members(expected, rgb, strokes)
    print("Verified 1,168 beam elements in the overview, 9,344 deformed 3D vector segments "
          "and displacement colours, 123 profile observations, and all 3,504 physical property "
          "colours/element locations in the three maps.")

def colour_at(values, reference, palette):
    ratio=(values-np.min(reference))/np.ptp(reference)
    band=np.floor((len(palette)-1)*ratio+.5).astype(int)
    return np.floor(palette[band]*255+.5).astype(int)

def check_members(expected, rgb, strokes):
    assert len(expected)==len(strokes),(len(expected),len(strokes))
    order=np.argsort(expected[:,0])
    xx=expected[order,0]
    seen=np.zeros(len(expected),bool)
    for colour,line in strokes:
        item=line.ravel()
        low,high=np.searchsorted(xx,[item[0]-.003,item[0]+.003])
        candidate=order[low:high]
        values=np.array([int(colour[i:i+2],16) for i in (1,3,5)])
        matches=candidate[(~seen[candidate]) &
                          (np.max(abs(expected[candidate]-item),axis=1)<.002) &
                          (np.max(abs(rgb[candidate]-values),axis=1)<=1)]
        assert len(matches)>0,(colour,item)
        seen[matches[0]]=True
    assert seen.all()

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh",type=Path)
    parser.add_argument("figures",type=Path)
    parser.add_argument("--magnification",type=float,default=20.,help="Translation scale used in panel b.")
    args=parser.parse_args()
    verify(args.mesh,args.figures,args.magnification)

