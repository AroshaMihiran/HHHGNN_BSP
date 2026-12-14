"""Check the three-component brace comparison and forces at FEM peak-load sites.

Use the manuscript_studies directory as the first argument and an output CSV
as the second. Each brace component is already normalized by the corresponding
forward test range. Forces in the output are downward magnitudes in kN.
"""
import csv
import math
from pathlib import Path
import sys


def read(file):
    with file.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def compute(root):
    splits = read(root/'data/scaffold_case_splits.csv')
    test = [{r['layout'] for r in splits if r[task+'_split']=='test'} for task in ('forward','inverse')]
    layouts = [{case.split('_lc')[0] for case in cases} for cases in test]
    assert [len(part) for part in test]==[1393,1418]
    assert [len(group) for group in layouts]==[150,150]
    assert len(test[0] & test[1])==120 and len(layouts[0] & layouts[1])==13
    combined = {}
    for row in read(root/'data/brace_horizontal_worked.csv'):
        if row['task']!='forward':
            continue
        assert int(row['n'])==34
        scores = [float(row[c+'_NRMSE']) for c in ('Ux','Uz','Ry')]
        combined[row['model']] = math.sqrt(sum(v*v for v in scores)/3)
    assert len(combined)==5
    for name, value in combined.items():
        yield ['0789_1kN_J1069','brace_joints',name,'combined_NRMSE_pct',value]
        yield ['0789_1kN_J1069','brace_joints',name,'reduction_from_H_pct',100*(1-value/combined['H'])]
    folder = root/'Heldout_examples/data'
    audit = {(r['case'],r['model']):r for r in read(folder/'original_load_audit.csv')}
    by_case = {}
    for row in read(folder/'example_metrics.csv'):
        case, code = row['case'], row['model']
        assert case in test[0] & test[1]
        name = dict(A1='GNN', A7='HHH+Phy')[code]
        source = audit[case,name]
        site = row['peak_ref_joint']
        assert site==source['largest_applied_joint']
        ref, pred = [-float(row[key]) for key in ('peak_ref_signed_kN','peak_pred_signed_kN')]
        assert math.isclose(ref,float(source['largest_applied_ref_kN']),abs_tol=1e-6)
        assert math.isclose(pred,float(source['inferred_there_kN']),abs_tol=1e-5)
        err = abs(ref-pred)
        by_case.setdefault(case,{})[name] = err
        yield [case,site,name,'applied_kN',ref]
        yield [case,site,name,'estimate_kN',pred]
        yield [case,site,name,'absolute_error_kN',err]
        yield [case,'scaffold',name,'Sz_NRMSE_pct',row['inverse_Sz_nrmse']]
    assert len(by_case)==4 and all(len(v)==2 for v in by_case.values())
    for case, group in by_case.items():
        print(case, min(group,key=group.get))


if __name__=='__main__':
    rows = list(compute(Path(sys.argv[1])))
    with Path(sys.argv[2]).open('w',encoding='utf8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['case','site','model','metric','value'])
        writer.writerows(rows)
