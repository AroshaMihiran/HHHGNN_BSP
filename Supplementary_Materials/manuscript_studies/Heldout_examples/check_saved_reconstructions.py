"""Reconstruct motions independently, using original held-out member/link/node prediction CSV exports."""
from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
import pandas as pd

def check(workspace,cases_file,paper_data,out):
    project=workspace.parents[1]/'BSP_Files/Bamboo_Scaffolding_Project'
    sys.path.insert(0,str(project/'gui/python'))
    from inverse_solver import FEMBridge
    bridge=FEMBridge(workspace/'BSP_Fem_Solver.py')
    cases=pd.read_csv(cases_file).case.to_list()
    combo='COMBO_SW_IL_WL'
    split=pd.read_csv(paper_data/'split_accuracy.csv')
    limits=split[(split.task=='forward') & (split.split=='test') & (split.model=='M1')].set_index('target')
    scales=(limits.FEM_max-limits.FEM_min).loc[['Ux','Uz','Ry']].to_numpy()
    score=[]
    for model,folder in [('GNN','A1_graph'),('HHH+Phy','A7_hetero_full_phys')]:
        base=project/'models/Final_Models/inverse'/folder
        tables={}
        for file,cols in [('member','member_id EA_pred_kN EI_pred_kNm2'),('link','link_id component predicted rigid k_pred'),('node','joint_id component supervised S_pred_kN')]:
            chunks=pd.read_csv(base/(file+'_predictions.csv'),usecols=['layout',*cols.split()],chunksize=250000)
            tables[file]=pd.concat([c[c.layout.isin(cases)] for c in chunks],ignore_index=True)
        for case in cases:
            ds=workspace.parent/'DATASET'/case
            j,m,l=[pd.read_csv(ds/n) for n in ['Joint_coordinate_FEM.csv','Member.csv','Link.csv']]
            fields=pd.read_csv(ds/'Joint_results_FEM.csv',usecols=['Load_Case','Joint_ID','Disp_U1_m','Disp_U3_m','Rot_R2_rad'])
            target=fields[fields.Load_Case.eq(combo)].set_index('Joint_ID').loc[j.Joint_ID,['Disp_U1_m','Disp_U3_m','Rot_R2_rad']].to_numpy(dtype=float)
            native=bridge.solve(j,m,l,combo)
            np.testing.assert_allclose(native['u'][:,[0,2,4]],target,rtol=5e-4,atol=5e-7)
            beam={r.member_id:(r.EA_pred_kN,r.EI_pred_kNm2) for r in tables['member'].itertuples() if r.layout==case}
            finite=tables['link'].query('layout==@case and predicted and not rigid')
            columns={'KUx':'KUx_kN_per_m','KUz':'KUz_kN_per_m','KRy':'KRy_kNm_per_rad'}
            overrides=defaultdict(dict)
            for r in finite.itertuples():
                overrides[r.link_id][columns[r.component]]=r.k_pred
            forces=tables['node'].query("layout==@case and component=='Sz' and supervised").set_index('joint_id').loc[j.Joint_ID]
            load=native['loads'].copy()
            free=~native['restraints'][:,2].astype(bool)
            load[free,2]=forces.S_pred_kN.to_numpy()[free]
            solved=bridge.solve(j,m,l,combo,beam_overrides=beam,link_overrides=overrides,applied_load_overrides=dict(zip(j.Joint_ID,load)))
            err=(solved['u'][:,[0,2,4]]-target)*1000.
            mmask=j.Connection_Type.ne('transom-ledger-offset')
            xmask=mmask & ~j.Connection_Type.isin(['ledger-joint','transom-ledger'])
            rmse=[np.sqrt(np.mean(err[mask,i]**2)) for i,mask in enumerate((xmask,mmask,mmask))]
            nrmse=100*np.array(rmse)/scales
            score.append(dict(case=case,model=model,**dict(zip(['Ux','Uz','Ry'],nrmse)),solver_relative_residual=solved['relative_residual']))
    table=pd.DataFrame(score)
    table.to_csv(out,index=False)
    print(table.to_string(index=False))
if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    for name in ['workspace','cases_file','paper_data','out']:
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    check(a.workspace.resolve(),a.cases_file,a.paper_data,a.out)

