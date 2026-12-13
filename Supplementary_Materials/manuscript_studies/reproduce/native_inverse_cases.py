"""Rebuild inverse case errors from the published test prediction and equation exports.

Usage: python native_inverse_cases.py PATH/Final_Models/inverse MANUSCRIPT_DATA OUT
The five masks and units follow the manuscript's original inverse evaluation.
"""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

MODELS=('A1_graph','A3_hetero_base','A4_hetero_base_bay','A5_hetero_full','A7_hetero_full_phys')
METRICS=('EA','EI','KUx','KUz','KRy','Sx','Sz')
def sums(groups,field,actual,estimated):
    error=np.asarray(estimated)-np.asarray(actual)
    assert np.isfinite(error).all()
    return pd.DataFrame({'layout':groups,'component':field,'ss':error**2}).groupby(['layout','component']).ss.agg(['sum','count'])

def compute(directory, families):
    components=[]
    for name, filecols in (
       ('member_predictions.csv','layout cls lnEA_true lnEA_pred lnEI_true lnEI_pred EA_true_kN EA_pred_kN EI_true_kNm2 EI_pred_kNm2 split_fp'),
       ('link_predictions.csv','layout link_type component rigid predicted ln_true ln_pred k_true k_pred split_fp'),
       ('node_predictions.csv','layout component supervised S_true_kN S_pred_kN split_fp'),
       ('equilibrium_rows.csv','layout component rho')):
        chunks=[]
        for df in pd.read_csv(directory/name,usecols=filecols.split(),chunksize=350000):
            if 'split_fp' in df: assert df.split_fp.eq('c393df66cc').all()
            if name.startswith('member'):
                assert df.cls.isin(['stand','bracing','ledger']).all()
                for field,physicalcols in [('EA',('EA_true_kN','EA_pred_kN')),('EI',('EI_true_kNm2','EI_pred_kNm2'))]:
                    chunks.append(sums(df.layout,field,df['ln'+field+'_true'],df['ln'+field+'_pred']))
                    scale=.001 if field=='EA' else 1.
                    chunks.append(sums(df.layout,'p_'+field,scale*df[physicalcols[0]],scale*df[physicalcols[1]]))
            elif name.startswith('link'):
                sub=df[df.predicted & ~df.rigid]
                assert sub.component.isin(METRICS[2:5]).all()
                chunks.append(sums(sub.layout,sub.component,sub.ln_true,sub.ln_pred))
                chunks.append(sums(sub.layout,'p_'+sub.component,sub.k_true,sub.k_pred))
            elif name.startswith('node'):
                sub=df[df.supervised]
                assert sub.component.isin(METRICS[-2:]).all()
                chunks.append(sums(sub.layout,sub.component,sub.S_true_kN,sub.S_pred_kN))
            else:
                assert df.component.isin(['Fx','Fz','My']).all()
                chunks.append(sums(df.layout,df.component,0.,df.rho))
        components.append(pd.concat(chunks).groupby(level=[0,1]).sum())
    score=pd.concat(components)
    assert score.index.is_unique and set(score.index.get_level_values(0))==set(families.index)
    ratio=(score['sum']/score['count']).unstack()
    assert not ratio.isna().any().any()
    result=ratio[list(METRICS)].pow(.5)
    result['EQ']=ratio[['Fx','Fz','My']].sum(axis=1)
    result['model']="M'"+directory.name[1]
    result['family']=families
    result['condition']='original'
    result['task']='inverse'
    result.index.name='case'
    pooled=score.groupby(level=1).sum()
    pooled['RMSE']=np.sqrt(pooled['sum']/pooled['count'])
    pooled['model']=result.model.iloc[0]
    return result.reset_index(),pooled.reset_index()

def main():
    parser=ArgumentParser(description=__doc__)
    for arg in ('inverse','paper','out'): parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    manifest=pd.read_csv(args.inverse/'split_manifest.csv')
    families=manifest.loc[manifest.split.eq('test')].set_index('layout',verify_integrity=True).geometry_fp
    common=pd.read_csv(args.paper/'scaffold_case_splits.csv').dropna(subset=['inverse_split']).set_index('layout')
    pd.testing.assert_series_equal(common.inverse_split.sort_index(),manifest.set_index('layout').split.sort_index(),check_names=False)
    assert len(families)==1418 and families.nunique()==150
    with ZipFile(args.paper/'family_sensitivity.zip') as z:
        prior=pd.read_csv(z.open('case_scores.csv.gz'),compression='gzip').query("task=='inverse' and condition=='original'").set_index(['model','case'])
    out=[]
    raw=[]
    args.out.mkdir(exist_ok=True,parents=True)
    for name in [MODELS[i] for i in (1,2,0,3,4)]:
        scores,metrics=compute(args.inverse/name,families)
        assert len(scores)==1418
        key=(scores.model.iloc[0],)
        if name in (MODELS[0],MODELS[3],MODELS[4]):
            old=prior.loc[key].sort_index()
            new=scores.set_index('case').sort_index()
            assert old.family.equals(new.family)
            for field in ['EA','EI','Sz','EQ']:
                np.testing.assert_allclose(old[field],new[field],rtol=5e-12,atol=1e-15)
        out.append(scores);raw.append(metrics)
        scores.to_csv(args.out/(name[:2]+'_native_cases.csv.gz'),index=False)
        print(name,scores[['EA','EI','Sz','EQ']].median().to_dict(),flush=True)
    results=pd.concat(out).sort_values(['model','case'])
    results.to_csv(args.out/'native_inverse_cases.csv.gz',index=False)
    pooled=pd.concat(raw,ignore_index=True).sort_values(['model','component'])
    pooled.to_csv(args.out/'native_inverse_pooled.csv',index=False)
    # Compare the log-rigidity score with the all-sample summary saved by the independent training exporter.
    saved=[]
    for name in MODELS:
        frame=pd.read_csv(args.inverse/name/'metrics.csv')
        if 'model_name' in frame: frame=frame.drop(columns='model_name')
        saved.append(frame)
        for field in ['EA','EI']:
            expected=frame.query("component==@field and scope=='all' and space=='log'").iloc[0]
            row=pooled[(pooled.model.eq("M'"+name[1]))&(pooled.component.eq(field))].iloc[0]
            assert expected['n']==row['count']
            np.testing.assert_allclose(expected.RMSE,row.RMSE,rtol=2e-12)
    pd.concat(saved,ignore_index=True).to_csv(args.out/'pooled_inverse_metrics.csv',index=False)

if __name__=='__main__': main()
