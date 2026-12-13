"""Audit empirical before/after-scaling extrema of the published encoders and targets.

Usage: python feature_ranges.py TASK PROJECT_ROOT FORWARD_CACHE OUTPUT
TASK is forward or inverse. PROJECT_ROOT contains models/Final_Models and core.
Only accepted original-mesh cases are read. All scalers are frozen from training.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data as ScaffoldData  # notebook cache class name

def case_partitions(models, task):
    """Use the distributed split IDs, with the original manifest as a fallback."""
    script=Path(__file__).resolve().parent
    for folder in [script,script.parent/'data']:
        saved=folder/'scaffold_case_splits.csv'
        if saved.exists():
            return pd.read_csv(saved).set_index('layout')[task+'_split'].dropna()
    if task=='forward':
        manifest=Path(json.loads((models/'forward/comparison_data/analysis_metadata.json').read_text())['split_manifest']['path'])
    else:
        manifest=models/'inverse/split_manifest.csv'
    return pd.read_csv(manifest).set_index('layout').split


def run(task, project, forward_cache, output):
    sys.path.insert(0, str(project/'core'))
    import inverse_data as inv
    root = project/'models/Final_Models'/task
    ck = torch.load(root/'A7_hetero_full_phys/model.pt', map_location='cpu', weights_only=False)
    assert ck['split_fp']==('0cefc944b0' if task=='forward' else 'c393df66cc')
    norm=ck['norm']
    if task=='forward':
        cache=forward_cache
        from forward_inference import prediction_mask
    else:
        cache=root/'cache_inv_v2_2_noD'
    cases=case_partitions(root.parent,task)
    assert cases.index.is_unique and set(cases.unique())=={'train','val','test'}
    nodes=['X','Y','Z','r_Ux','r_Uy','r_Uz']
    frames=['stand','ledger','transom','bracing']
    stats={}
    def observe(key, values):
        if not len(values):return
        values=np.asarray(values)
        a,b=values.min(axis=0),values.max(axis=0)
        assert np.isfinite(a).all() and np.isfinite(b).all(),key
        n=len(values)
        if key in stats:
            old,lo,hi=stats[key]
            stats[key]=(old+n,np.minimum(a,lo),np.maximum(b,hi))
        else: stats[key]=(n,a,b)
    for seq,(case,partition) in enumerate(cases.items(),1):
        d=torch.load(cache/(case+'.pt'), map_location='cpu', weights_only=False)
        assert str(d.tag)==case and not getattr(d,'normalised',False)
        observe((partition,'joint','all'),d.x.numpy())
        e=d.hyperedge_type.numpy(); attr=d.hyperedge_attr.numpy()
        for k,family in enumerate(frames):
            observe((partition,'beam',family),attr[e==k,:14 if task=='forward' else 9])
        observe((partition,'lashing','all'),attr[e==4,:12 if task=='forward' else 9])
        if task=='forward':
            mask=prediction_mask(d.conn_type,ck['drop_rules'])
            for c,t in enumerate(ck['targets']):
                observe((partition,'forward_target',t),d.y.numpy()[mask[:,c],c:c+1])
        else:
            for c,name in enumerate(inv.BEAM_TGT):
                observe((partition,'member_target',name),d.beam_y.numpy()[d.beam_mask.numpy()[:,c],c:c+1])
            for c,name in enumerate(inv.LINK_TGT):
                for j,family in enumerate(inv.LINK_TYPES):
                    sel=(d.link_type_id.numpy()==j)&d.link_mask.numpy()[:,c]
                    observe((partition,'lashing_target',family+'/'+name),d.link_y.numpy()[sel,c:c+1])
            for c,name in enumerate(inv.FORCE_TGT):
                observe((partition,'force_target',name),d.force_y.numpy()[d.force_mask.numpy()[:,c],c:c+1])
        if seq%1500==0:print(task,seq,flush=True)
    results=[]
    for (partition,role,kind),(n,lo,hi) in stats.items():
        def one(k,channel,unit,transform,mu=0.,sd=1.,s0=1.,raw='identity'):
            pair=torch.tensor([lo[k],hi[k]],dtype=torch.float32)
            m,sd,s0=map(float,(mu,sd,s0))
            encoded=(torch.asinh(pair/s0) if 'asinh' in transform else pair)
            z=(encoded-m)/sd
            phys=pair.double()
            if raw=='log':phys=phys.exp()
            if raw=='log1p':phys=phys.expm1()
            results.append([task,partition,role,kind,channel,unit,n,*phys.tolist(),*z.tolist(),transform,s0,m,sd])
        if role=='joint':
            names=(ck['node_feats'] if task=='forward' else inv.NODE_FEATS)
            for k,ch in enumerate(names):
                u='m' if k<3 else ('flag' if k<6 else ('kN' if task=='forward' else ('m' if k<8 else 'rad')))
                if task=='forward':
                    one(k,ch,u,'z' if k<3 else 'identity',norm['xmu'][k],norm['xsd'][k])
                elif k<3:one(k,ch,u,'z',norm['coord_mu'][k],norm['coord_sd'][k])
                elif k<6:one(k,ch,u,'identity')
                else:one(k,ch,u,'asinh_z',norm['resp_mu'][k-6],norm['resp_sd'][k-6],norm['resp_s0'][k-6])
        elif role=='beam':
            if task=='forward':
                units=['1','1','1','m','m','m','kN/m2','m2','m4','kN/m3','kN/m','kN m','kN','kN/m']
                for k,ch in enumerate(ck['beam_cols']):
                    one(k,ch,units[k],'identity' if k<3 else 'z',norm['emu'][kind][k],norm['esd'][kind][k])
            else:
                for k,ch in enumerate(inv.BEAM_COLS):
                    unit=('m' if k in (3,4) else ('rad' if k in (6,7,8) else '1'))
                    if k<3:one(k,ch,unit,'identity')
                    elif k<5:one(k,ch,unit,'z',norm['bgeo_mu'][k-3],norm['bgeo_sd'][k-3])
                    else:one(k,ch,unit,'asinh_z',norm['bdef_mu'][k-5],norm['bdef_sd'][k-5],norm['bdef_s0'][k-5])
        elif role=='lashing':
            if task=='forward':
                for k,ch in enumerate(ck['link_cols']):
                    one(k,ch,'kN/m' if k<3 else ('kN m/rad' if k<6 else 'flag'),
                        'log1p_z' if k<6 else 'identity',norm['emu']['link'][k],norm['esd']['link'][k],
                        raw='log1p' if k<6 else 'identity')
            else:
                for k,ch in enumerate(inv.LINK_COLS):
                    if k<6:one(k,ch,'flag','identity')
                    else:one(k,ch,'m' if k<8 else 'rad','asinh_z',norm['ldef_mu'][k-6],norm['ldef_sd'][k-6],norm['ldef_s0'][k-6])
        elif role=='forward_target':
            k=ck['targets'].index(kind)
            one(0,kind,'mm' if k<2 else 'mrad','z',norm['ymu'][k],norm['ysd'][k])
        elif role=='member_target':
            k=inv.BEAM_TGT.index(kind)
            one(0,kind,'kN' if k==0 else 'kN m2','log_z',norm['beam_mu'][k],norm['beam_sd'][k],raw='log')
        elif role=='lashing_target':
            family,ch=kind.split('/'); idx=inv.LINK_TYPES.index(family); k=inv.LINK_TGT.index(ch)
            one(0,ch,'kN/m' if k<2 else 'kN m/rad','log_z',norm['link_mu'][idx,k],norm['link_sd'][idx,k],raw='log')
        elif role=='force_target':
            k=inv.FORCE_TGT.index(kind)
            one(0,kind,'kN','asinh_z',norm['force_mu'][k],norm['force_sd'][k],norm['force_s0'][k])
    cols=['task','split','role','type','channel','unit','observations','physical_min','physical_max','network_min','network_max','transformation','s0','mean','scale']
    result=pd.DataFrame(results,columns=cols)
    if task=='inverse':
        official=pd.read_csv(root/'normalized_target_ranges.csv').rename(columns={'component':'channel'})
        mask=result.role.str.contains('target')
        chk=result[mask].groupby(['split','channel']).agg(n=('observations','sum'),lo=('network_min','min'),hi=('network_max','max')).reset_index()
        chk=chk.merge(official,on=['split','channel'],suffixes=('','_saved'),validate='one_to_one')
        assert len(chk)==21 and (chk.n==chk.n_saved).all()
        np.testing.assert_allclose(chk[['lo','hi']],chk[['min','max']],atol=2e-5)
    output.mkdir(parents=True,exist_ok=True)
    result.to_csv(output/(task+'_feature_ranges.csv'),index=False,float_format='%.11g')
    print(cases.value_counts().to_dict(),len(result),flush=True)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('task',choices=['forward','inverse'])
    for key in ['project','forward_cache','output']:p.add_argument(key,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    run(**vars(a))
