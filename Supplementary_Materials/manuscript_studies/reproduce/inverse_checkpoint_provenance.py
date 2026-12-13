"""Record actual inference weights, selected checkpoints and matching input signatures.

python inverse_checkpoint_provenance.py FINAL_MODELS PREVIOUS_CHECKPOINT_MANIFEST OUTPUT
Existing records remain verifiable and the additional inverse entries are added in model order.
"""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import sys

import pandas as pd
import torch


def record(final_models, previous_manifest, output):
    sys.path.insert(0, str(final_models.parent.parent/'core'))
    from inverse_architectures import build_inverse_model, param_counts
    previous=json.loads(previous_manifest.read_text(encoding='utf-8'))
    manifest=[row for row in previous if row['task']=='forward']
    specifications=[]
    for path in sorted((final_models/'inverse').glob('A*/model.pt')):
        folder=path.parent
        if folder.name.split('_')[0] not in {'A1','A3','A4','A5','A7'}:
            continue
        best_path=folder/'model_best.pt'
        export=torch.load(path,map_location='cpu',weights_only=False)
        best=torch.load(best_path,map_location='cpu',weights_only=False)
        for key in ['split_fp','data_fp','norm_fp','schema','seed','config']:
            assert export[key]==best[key]
        assert export['state_dict'].keys()==best['state_dict'].keys()
        for key,value in export['state_dict'].items():
            assert torch.equal(value,best['state_dict'][key]),(path,key)
        history=pd.read_csv(folder/'loss_history.csv')
        epoch=export['best_epoch']
        assert epoch==best['epoch']
        score=history.loc[history.epoch.eq(epoch),'va_SUP'].item()
        assert abs(score-export['best_score'])<2e-8
        model="M'"+folder.name[1]
        row=dict(task='inverse',label=model,checkpoint=best_path.relative_to(final_models).as_posix(),
                 sha256=hashlib.sha256(best_path.read_bytes()).hexdigest(),selected_epoch=epoch,
                 seed=export['seed'],split_fingerprint=export['split_fp'],
                 inference_file=path.relative_to(final_models).as_posix(),
                 inference_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 best_weights_equal_inference_export=True)
        prior=[x for x in previous if x['task']=='inverse' and x['label']==model]
        if prior:
            assert len(prior)==1 and row==prior[0]
        manifest.append(row)
        net=build_inverse_model(export['config'])
        net.load_state_dict(export['state_dict'],strict=True)
        assert param_counts(net)['total']==param_counts(net)['trainable']
        run=json.loads((folder/'training_runtime.json').read_text())
        specifications.append(dict(model=model,backbone=export['config']['backbone'],
              relation_families='|'.join(export['config']['fams']),parameters=param_counts(net)['total'],
              initial_learning_rate=history['lr'].iloc[0],best_epoch=epoch,epochs=len(history),selected_va_SUP=score,
              training_wall_hours=run['total_training_wall_seconds']/3600,data_fp=export['data_fp'],
              norm_fp=export['norm_fp'],schema=export['schema'],split_fp=export['split_fp'],seed=export['seed']))
    config=pd.DataFrame(specifications)
    for key in ['data_fp','norm_fp','schema','split_fp','seed']:
        assert config[key].nunique()==1,key
    assert len(manifest)==10 and len(config)==5
    output.mkdir(parents=True,exist_ok=True)
    (output/'checkpoints.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    config.to_csv(output/'inverse_checkpoint_metadata.csv',index=False)

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('final_models','previous_manifest','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    record(args.final_models,args.previous_manifest,args.output)
