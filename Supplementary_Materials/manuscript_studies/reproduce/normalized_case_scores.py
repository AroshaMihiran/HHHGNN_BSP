"""Recover physical-scale NRMSE and the separate equilibrium score per held-out scaffold.

Usage: python reproduce/normalized_case_scores.py Final_Models data regenerated
All models use the same eligible reference range per output. The case RMSE uses
only that case's eligible observations. The split RMSE weights observations.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ('A1_graph', 'A3_hetero_base', 'A4_hetero_base_bay', 'A5_hetero_full', 'A7_hetero_full_phys')
FORWARD = {'Ux':'U1', 'Uz':'U3', 'Ry':'R2'}


def beam_scores(directory):
    columns = ['layout','cls','split_fp','EA_true_kN','EA_pred_kN','EI_true_kNm2','EI_pred_kNm2']
    blocks = []
    for frame in pd.read_csv(directory/'member_predictions.csv', usecols=columns, chunksize=100000):
        assert frame.split_fp.eq('c393df66cc').all() and frame.cls.isin(['stand','bracing','ledger']).all()
        physical = pd.DataFrame({'case':frame.layout, 'count':1,
            'EA':((frame.EA_pred_kN-frame.EA_true_kN)*.001)**2,
            'EI':(frame.EI_pred_kNm2-frame.EI_true_kNm2)**2})
        blocks.append(physical.groupby('case',sort=False).sum())
    grouped = pd.concat(blocks).groupby(level=0).sum()
    assert len(grouped)==1418 and grouped['count'].sum()==945014
    return grouped


def case_scores(weights, data, output, workers):
    split = pd.read_csv(data/'split_accuracy.csv').query("split=='test'")
    assert len(split)==50
    scales = split.groupby(['task','target'])[['FEM_min','FEM_max']]
    assert scales.nunique().eq(1).all().all()
    extrema = scales.first()
    width = extrema.FEM_max-extrema.FEM_min
    forward = pd.read_csv(weights/'forward/comparison_data/per_layout_metrics.csv')
    inverse = pd.read_csv(data/'native_inverse_cases.csv.gz')
    archived = pd.read_csv(data/'archived_test_rmse.csv').set_index(['task','model','target'])
    blocks = []
    def record(task, model, case, name, score):
        values = np.asarray(score)
        assert np.isfinite(values).all() and (values>0).all() and case.is_unique
        if name!='EQ':
            values = 100*values/width.loc[(task,name)]
        blocks.append(pd.DataFrame(dict(task=task,model=model,case=case,component=name,value=values)))

    def checked_rmse(task, model, target, data_sum, count):
        ref = archived.loc[(task,model,target)]
        assert count.sum()==ref.n
        np.testing.assert_allclose(np.sqrt(data_sum.sum()/count.sum()),ref.pooled_RMSE,rtol=1e-10)
        return np.sqrt(data_sum/count)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        beams = pool.map(beam_scores,[weights/'inverse'/m for m in MODELS])
        for folder, beam in zip(MODELS,beams):
            m = 'M'+folder[1]
            f = forward[forward.model.eq(folder[:2])].set_index('layout',verify_integrity=True)
            g = inverse[inverse.model.eq("M'"+folder[1])].set_index('case',verify_integrity=True)
            assert len(f)==1393 and len(g)==1418 and set(g.index)==set(beam.index)
            for target, raw in FORWARD.items():
                rmse = checked_rmse('forward',m,target,f['SSE_'+raw],f['n_'+raw])
                np.testing.assert_allclose(rmse,f['RMSE_'+raw],rtol=1e-12)
                record('forward',m,f.index,target,rmse)
            record('forward',m,f.index,'EQ',f.EQ)
            for target in ('EA','EI'):
                rmse = checked_rmse('inverse',m,target,beam[target],beam['count'])
                record('inverse',m,beam.index,target,rmse)
            record('inverse',m,g.index,'Sz',g.Sz)
            record('inverse',m,g.index,'EQ',g.EQ)
    df = pd.concat(blocks,ignore_index=True).sort_values(['task','model','case','component'])
    assert len(df)==4*5*(1393+1418) and not df.duplicated(['task','model','case','component']).any()
    output.mkdir(parents=True,exist_ok=True)
    df.to_csv(output/'normalized_native_cases.csv.gz',index=False,compression={'method':'gzip','mtime':0})

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('weights','data','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--workers',type=int,default=3)
    case_scores(**vars(parser.parse_args()))
