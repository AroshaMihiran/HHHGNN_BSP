"""Check finite-element loads against the original held-out GNN and HHH+Phy force exports."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import pandas as pd

def verify(examples,dataset,models,out):
    selected=pd.read_csv(examples).case.tolist()
    summary=[]
    for model,folder in [('GNN','A1_graph'),('HHH+Phy','A7_hetero_full_phys')]:
        fields=[]
        for chunk in pd.read_csv(models/folder/'node_predictions.csv',chunksize=220000,
                                 usecols=['layout','joint_id','component','supervised','S_true_kN','S_pred_kN']):
            fields.append(chunk[chunk.layout.isin(selected)&chunk.component.eq('Sz')])
        native=pd.concat(fields,ignore_index=True)
        for case in selected:
            joints=pd.read_csv(dataset/case/'Joint_coordinate_FEM.csv').set_index('Joint_ID')
            fem=pd.read_csv(dataset/case/'Joint_results_FEM.csv',usecols=['Joint_ID','Load_Case','React_F3_kN'])
            fem=fem[fem.Load_Case=='COMBO_SW_IL_WL'].set_index('Joint_ID').loc[joints.index]
            predicted=native[native.layout==case].set_index('joint_id',verify_integrity=True).loc[joints.index]
            assert predicted.supervised.all()
            free=(joints.Z.abs().ge(1e-6)&joints.Connection_Type.ne('bracing-base-offset')
                  &~(joints.has_putlog.eq(1)&joints.restrain_U3.eq(1)))
            gravity=joints.self_weight_kN
            external=joints.working_load_kN+joints.impact_load_kN
            true_signed=-gravity-external+fem.React_F3_kN
            np.testing.assert_allclose(true_signed,predicted.S_true_kN,rtol=2e-6,atol=2e-6)
            pred_external=-predicted.S_pred_kN-gravity
            error=pred_external-external
            loaded=external.gt(0)&free
            unloaded=external.eq(0)&free
            assert not (external.gt(0)&~free).any()
            joint=external[loaded].idxmax()
            summary.append(dict(case=case,model=model,free=int(free.sum()),loaded=int(loaded.sum()),
                                largest_applied_joint=joint,largest_applied_ref_kN=external.loc[joint],
                                inferred_there_kN=pred_external.loc[joint],
                                loaded_site_RMSE_kN=np.sqrt(np.mean(error[loaded]**2)),
                                unloaded_site_RMSE_kN=np.sqrt(np.mean(error[unloaded]**2)),
                                free_site_RMSE_kN=np.sqrt(np.mean(error[free]**2)),
                                max_abs_error_at_unloaded_site_kN=error[unloaded].abs().max()))
    result=pd.DataFrame(summary)
    result.to_csv(out,index=False)
    print(result.to_string(index=False))
if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    for name in ['examples','dataset','inverse_models','out']:
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    verify(a.examples,a.dataset,a.inverse_models,a.out)

