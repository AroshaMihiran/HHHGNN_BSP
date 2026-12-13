"""Measure published solvers on the same original-mesh cases and record training logs.

python benchmark_cost.py PROJECT_ROOT RAW_DATASET FORWARD_CACHE OUTPUT_DIRECTORY
The timed graph builds use in-memory original tables. Accelerator timers include
synchronisation and exclude checkpoint loading, transfers and postprocessing.
"""
from pathlib import Path
from argparse import ArgumentParser
import json
import os
import random
import sys
import time

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data as ScaffoldData
from feature_ranges import case_partitions

def run(project, dataset, cache, output):
    sys.path[:0] = [str(project / k) for k in ('core','gui/python','fem','generation')]
    import forward_inference as fw
    from inverse_backend import InverseEngine, ID
    from fem_solver import ScaffoldFEM
    from layout_generator import ScaffoldLayout, DEFAULTS
    root = project/'models/Final_Models'
    output.mkdir(parents=True,exist_ok=True)
    logs=[]
    for task, choices in [('forward',[1,3,4,5,7]),('inverse',[1,3,4,5,7])]:
        for i in choices:
            folder=next((root/task).glob(f'A{i}_*'))
            log=json.loads((folder/'training_runtime.json').read_text())
            logs.append(dict(task=task,model=folder.name,epochs=log['timed_completed_epochs'],
                 unique_epochs=log['timed_unique_epochs'],wall_seconds=log['total_training_wall_seconds'],
                 training_seconds=log['total_train_phase_seconds'],validation_seconds=log['total_validation_phase_seconds']))
    pd.DataFrame(logs).to_csv(output/'training_costs.csv',index=False)
    test=[set(x.index[x.eq('test')]) for x in [case_partitions(root,task) for task in ['forward','inverse']]]
    both=test[0]&test[1]
    assert len(both)==120
    order=sorted((len(torch.load(cache/(case+'.pt'),map_location='cpu',weights_only=False).x),case) for case in both)
    selected=[order[int((i+.5)*len(order)/12)] for i in range(12)]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    if not torch.cuda.is_available(): raise ValueError('CUDA required')
    model=fw.load_checkpoint(root/'forward/A7_hetero_full_phys/model.pt',device='cuda')
    defs=fw.load_graph_defs(project/'training/train_forward.ipynb')
    fw.check_against_checkpoint(defs,model)
    inverse=InverseEngine(root/'inverse/A7_hetero_full_phys/model.pt',device='cuda',expected_model='A7')
    records=[]
    def timed(case,stage,n,rep,fn,gpu=False):
        if gpu: torch.cuda.synchronize()
        t=time.perf_counter(); result=fn()
        if gpu: torch.cuda.synchronize()
        elapsed=time.perf_counter()-t
        records.append(dict(layout=case,stage=stage,joints=n,replicate=rep,seconds=elapsed))
        return result
    with torch.inference_mode():
        for nj,case in selected:
            fold=dataset/case
            j,m,lk,obs=[pd.read_csv(fold/name,low_memory=False) for name in ['Joint_coordinate_FEM.csv','Member.csv','Link.csv','Joint_results_FEM.csv']]
            assert len(j)==nj
            target=obs.loc[obs.Load_Case.eq(inverse.case)].set_index('Joint_ID').loc[j.Joint_ID,['Disp_U1_m','Disp_U3_m','Rot_R2_rad']].to_numpy()
            def fem():
                s=ScaffoldFEM(j,m,lk); s.solve(); return s
            def build_f():
                raw=fw.make_graph(defs,j,m,lk,tag=case)
                return fw.normalise_graph(raw,model.norm,defs)
            def build_i():
                raw=ID.build_layout(j,m,lk,obs,inverse.case,case,use_D=inverse.use_D)
                return ID.normalise(raw,inverse.norm)
            for rep in range(3):
                st=timed(case,'fem',nj,rep,fem)
                f=timed(case,'forward_graph',nj,rep,build_f)
                inv=timed(case,'inverse_graph',nj,rep,build_i)
            calculated=st.U[inverse.case].reshape(-1,6)[:,[0,2,4]]
            diff=np.abs(calculated-target)
            print(case,'joints',nj,'FEM check max',diff.max(axis=0),flush=True)
            np.testing.assert_allclose(calculated,target,atol=1e-6,rtol=1e-4)
            f=f.to('cuda'); inv=inv.to('cuda')
            for warm in range(5):
                model.network(f); inverse.net(inv)
            torch.cuda.synchronize()
            for rep in range(20):
                timed(case,'forward_prediction',nj,rep,lambda:model.network(f),gpu=True)
                timed(case,'inverse_prediction',nj,rep,lambda:inverse.net(inv),gpu=True)
            pd.DataFrame(records).to_csv(output/'case_costs.csv',index=False)
    # The historical generator made 10 configurations from a shared geometry.
    # New, fixed-seed families supply a generator-throughput benchmark only.
    for seed in range(12):
        for rep in range(3):
            random.seed(717560+seed); np.random.seed(717560+seed)
            fam=ScaffoldLayout(seed,dict(DEFAULTS))
            t=time.perf_counter(); result=fam.generate_multi_load(10)
            wall=time.perf_counter()-t
            assert len(result)==10
            records.append(dict(layout=f'generated_family_{seed:02d}',stage='configuration_generation',
                   joints=np.nan,replicate=rep,seconds=wall/10))
    df=pd.DataFrame(records)
    df.to_csv(output/'case_costs.csv',index=False)
    med=df.groupby(['stage','layout']).seconds.median().reset_index()
    report=med.groupby('stage').seconds.agg(count='count',q25=lambda x:x.quantile(.25),median='median',q75=lambda x:x.quantile(.75))
    report.to_csv(output/'runtime_summary.csv')
    print(report)

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for key in ['project','dataset','cache','output']:parser.add_argument(key,type=Path)
    run(**{k:v.resolve() for k,v in vars(parser.parse_args()).items()})
