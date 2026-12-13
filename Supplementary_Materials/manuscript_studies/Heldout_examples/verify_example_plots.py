"""Validate every plotted force arrow and displayed error value.

python verify_example_plots.py FIELD_DIRECTORY FIGURE_DIRECTORY
"""
import argparse
from collections import Counter
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np
import pypdfium2 as pdf

CASES=('layout_0496_lc3','layout_0902_lc6','layout_0306_lc7','layout_0918_lc5')
NS={'svg':'http://www.w3.org/2000/svg'}
FLOAT=r"[-+]?(?:[0-9]*\.?[0-9]+)(?:[Ee][-+]?[0-9]+)?"


def vertices(path):
    vals=np.array(re.findall(FLOAT,path.attrib['d']),float)
    return vals.reshape(-1,2)


def find(svg,key):
    return svg.find(".//svg:g[@id='"+key+"']",NS)


def arrows(svg,values,name,scale,tips):
    values=np.asarray(values)
    mask=np.isfinite(values)&(values!=0)
    expected=values[mask]
    group=find(svg,name)
    if not len(expected):
        assert group is None
        return 0
    paths=group.findall("svg:path",NS)
    assert len(paths)==len(expected),name
    for path,value,tip in zip(paths,expected,tips[mask]):
        points=vertices(path)
        np.testing.assert_allclose(points[0],tip,atol=1.8e-6,rtol=0,err_msg=name)
        # SVG's page Y axis is positive down. Positive live loads have tails
        # below and heads above the application node.
        expected_signed_length=scale*value
        actual_signed_length=points[3,1]-points[0,1]
        assert np.isclose(actual_signed_length,expected_signed_length,atol=1.2e-6,rtol=0.),(name,value,actual_signed_length)
        assert np.all((points[:,0]>=2)&(points[:,0]<=682)&(points[:,1]>=0)&(points[:,1]<=418))
    return len(paths)


def projected_fields(xyz, motion):
    # Independent reproduction of the camera in the original three-dimensional plates.
    x=xyz[:,0]+20.*motion[:,0]
    y=xyz[:,1]
    z=xyz[:,2]+20.*motion[:,1]
    a,b=np.radians([25,15])
    return np.column_stack([x*np.cos(a)-y*np.sin(a),
                            -(x*np.sin(a)+y*np.cos(a))*np.sin(b)-z*np.cos(b)])


def reference_pose(svg,case,f):
    """Recover the print scale and origin from ground pins, then check every FEM stroke."""
    xyz=f["xyz"]
    target=projected_fields(xyz,f["fem_motion"])
    ground=(np.abs(xyz[:,2])<1.e-8)&f["restraints"][:,:3].all(axis=1)
    anchors=target[ground]
    printed=np.array([vertices(p)[0] for p in find(svg,case+"_ground_pins").findall("svg:path",NS)])
    assert len(anchors)==len(printed)
    centered=anchors-anchors.mean(axis=0)
    scale=np.sum(centered*(printed-printed.mean(axis=0)))/np.sum(centered**2)
    assert scale>0
    coords=(target-anchors.mean(axis=0))*scale+printed.mean(axis=0)
    np.testing.assert_allclose(coords[ground],printed,atol=1.6e-6,rtol=0)
    ends=f["beam_ends"]
    front=(xyz[ends,1]==xyz[:,1].min()).all(axis=1)
    rear=(xyz[ends,1]==xyz[:,1].max()).all(axis=1)
    for name,which in (("front",front),("rear",rear),("cross",~(front|rear))):
        group=find(svg,case+"_"+name)
        paths=group.findall("svg:path",NS)
        strokes=np.array([vertices(p) for p in paths])
        np.testing.assert_allclose(strokes,coords[ends[which]],atol=1.8e-6,rtol=0.)
    return coords, scale, printed.mean(axis=0)-scale*anchors.mean(axis=0)


def model_strokes(svg, case, task, model, f, ref, scale, origin, dx):
    predicted=f[f"{task}_motion_{model}"]
    observed=f["fem_motion"]
    mask=f["forward_mask"].astype(bool)
    typical=np.sqrt([np.mean(observed[m,c]**2) for c,m in enumerate(mask.T)])
    squared=np.where(mask,((predicted-observed)/typical)**2,0.).sum(axis=1)
    valid=mask.sum(axis=1)
    score=np.full(len(valid),np.nan)
    np.divide(squared,valid,where=valid>0,out=score)
    score=100.*np.sqrt(score)
    pose=projected_fields(f["xyz"],predicted)*scale+origin+[dx,0.]
    ref=ref+[dx,0.]
    edges=f["beam_ends"]
    rear=np.all(f["xyz"][edges,1]==f["xyz"][:,1].max(),axis=1)
    checked=0
    for label,face in (("back",rear),("other",~rear)):
        end=edges[np.isfinite(score[edges]).all(axis=1)&face]
        mapped=np.sqrt(np.clip(score[end]/100.,0,1))
        groups=np.clip(np.ceil(18.*abs(mapped[:,0]-mapped[:,1])),1,12).astype(int)
        for group in np.unique(groups):
            selected=end[groups==group]
            t=np.linspace(0,1,group+1)[None,:,None]
            curves=[xy[selected[:,0],None,:]*(1-t)+xy[selected[:,1],None,:]*t for xy in (pose,ref)]
            pred,truth=curves
            lines=np.stack([pred[:,:-1],pred[:,1:]],axis=2).reshape(-1,2,2)
            fills=np.stack([truth[:,:-1],truth[:,1:],pred[:,1:],pred[:,:-1]],axis=2).reshape(-1,4,2)
            prefix=f"{case}_{task}_{model}_{label}_"
            for kind,expected in (("motion",lines),("gap",fills)):
                g=find(svg,prefix+kind+"_"+str(group))
                paths=np.array([vertices(path)[:len(expected[0])] for path in g.findall("svg:path",NS)])
                np.testing.assert_allclose(paths,expected,atol=2.e-6,rtol=0)
            checked+=len(lines)
    return checked


def check(folder,output):
    fields=[]
    for case in CASES:
        with np.load(folder/f'fields_{case}.npz',allow_pickle=False) as f:
            fields.append(dict(f))
    maximum=max(np.max(np.abs(f[k][np.isfinite(f[k])])) for f in fields
                for k in ('true_live_z_kN','working_z_kN','impact_z_kN','inverse_live_z_kN_A1','inverse_live_z_kN_A7'))
    per_kn=min(12.,29./maximum)
    cedges=np.linspace(5.,679.,6)
    n_arrows=n_labels=n_pieces=0
    for letter,start in [('a',0),('b',2)]:
        stem=output/('Figure_16_heldout_comparison_'+letter)
        if not stem.with_suffix('.svg').is_file():
            stem=output/('heldout_comparison_'+letter)
        svg=ET.parse(stem.with_suffix('.svg')).getroot()
        doc=pdf.PdfDocument(stem.with_suffix('.pdf'))
        text=' '.join(doc[0].get_textpage().get_text_range().split())
        assert doc[0].get_size()==(684.,418.)
        assert "In-plane translations ×20" in text, "Motion scale absent or incorrect"
        assert "Loaded Unloaded" not in text and "minus applied force" not in text and "Combined" in text
        labels=[]
        for i in range(start,start+2):
            f=fields[i]
            case=CASES[i]
            centers,scale,origin=reference_pose(svg,case,f)
            for j,(task,model) in enumerate((("forward","A1"),("forward","A7"),("inverse","A1"),("inverse","A7")),1):
                n_pieces+=model_strokes(svg,case,task,model,f,centers,scale,origin,cedges[j]-cedges[0])
            both=(f["working_z_kN"]!=0)&(f["impact_z_kN"]!=0)
            for key,dx in (('working',-.85),('impact',.85)):
                tips=centers.copy()
                tips[both,0]+=dx
                n_arrows+=arrows(svg,f[key+'_z_kN'],case+'_'+key,per_kn,tips)
            free=f['free_z'].astype(bool)
            peak=np.argmax(np.abs(f["true_live_z_kN"]))
            assert str(f["joint_ids"][peak]) in text
            labels.append(format(-f["true_live_z_kN"][peak],'.2f'))
            for j,m in enumerate(('A1','A7'),3):
                labels.append(format(-f["inverse_live_z_kN_"+m][peak],'.2f'))
                for k,value,dx in [('true_live',f['true_live_z_kN'],-.90),('inferred_live',f['inverse_live_z_kN_'+m],.90)]:
                    tips=centers[free].copy()
                    tips[:,0]+=cedges[j]-cedges[0]+dx
                    n_arrows+=arrows(svg,value[free],case+'_'+m+'_'+k,per_kn,tips)
            for task in ('forward','inverse'):
                for m in ('A1','A7'):
                    labels.extend([format(v,'.3f') for v in f[f'{task}_{m}_motion_nrmse']])
                    if task=='inverse':
                        labels.extend([format(v,f'.{d}f') for v,d in zip(f[f'inverse_{m}_target_nrmse'],(2,2,3))])
                    mstr,power=format(float(f[f'{task}_{m}_eq']),'.2e').split('e')
                    labels.append(mstr)
        for label,count in Counter(labels).items():
            assert text.count(label)>=count,(letter,label,count)
        n_labels+=len(labels)
    print(f'Checked {n_pieces} model segments and their error fills, {n_arrows} signed arrows, {n_labels} displayed coefficients and metrics; {per_kn:.6f} pt/kN.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fields',type=Path)
    p.add_argument('output',type=Path)
    q=p.parse_args()
    check(q.fields,q.output)

