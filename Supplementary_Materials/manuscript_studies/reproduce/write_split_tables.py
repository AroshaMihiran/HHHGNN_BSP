"""Typeset pooled range-normalized errors in the training, validation and test partitions.

python reproduce/write_split_tables.py data/split_accuracy.csv split_tables.tex --target-ranges-tex core_ranges.tex
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {'M1':'GNN','M3':'H','M4':'HH','M5':'HHH','M7':'HHH+Phy'}
MODEL_COLOURS = dict(zip(MODELS, ('modelGNN', 'modelH', 'modelHH', 'modelHHH', 'modelPhysics')))
SPLITS = {'train':'Train','val':'Val.','test':'Test'}
TARGETS = {'forward':('Uz','Ux','Ry'),'inverse':('EI','KUz','Sz','EA','KUx','KRy','Sx')}
SYMBOLS = dict(zip(('Ux','Uz','Ry','EA','EI','KUx','KUz','KRy','Sx','Sz'),
                   ('$U_x$','$U_z$','$R_y$','$EA$','$EI$','$K_{Ux}$','$K_{Uz}$','$K_{Ry}$','$S_x$','$S_z$')))


def normalize(frame):
    reference_range = frame.FEM_max-frame.FEM_min
    assert reference_range.gt(0).all()
    nrmse = 100*frame.RMSE/reference_range
    np.testing.assert_allclose(frame.range_NRMSE_percent,nrmse,rtol=5e-13)
    frame = frame.copy()
    frame['range_NMAE_percent'] = 100*frame.MAE/reference_range
    assert (frame.range_NMAE_percent<=frame.range_NRMSE_percent).all()
    return frame


def format_comparison(values, digits):
    """Keep true ties and expose any rounded tie with a non-winning score."""
    best = values.min()
    while any(value != best and f'{value:.{digits}f}' == f'{best:.{digits}f}' for value in values):
        digits += 1
    cells = {}
    for model, value in values.items():
        label = f'{value:.{digits}f}'
        cells[model] = (rf'\bestresult{{{MODEL_COLOURS[model]}}}{{{label}}}'
                        if value == best else label)
    return cells


def render(data, output):
    records = normalize(data).set_index(['task','model','target','split'],verify_integrity=True)
    assert len(records)==150
    lines = []
    for task, components in TARGETS.items():
        forward = task=='forward'
        description = 'Forward prediction errors on the original meshes.' if forward else (
            'Errors in the predicted rigidities, lashing stiffnesses and net forces on the original meshes.')
        rank_note = ('Each row highlights the lowest NRMSE (left of the slash) and NMAE (right) separately.'
                     if forward else 'Highlights mark the lowest NRMSE and NMAE separately in each row.')
        if forward:
            rank_note += r' For training $U_x$, HH has the lowest NRMSE and HHH the lowest NMAE.'
        lines += [r'\begin{papertable}\centering\small',
                  r'\setlength{\tabcolsep}{4pt}',
                  r'\caption{'+description+r' Errors are percentages of the reference range $D_y$ for each target and partition (Eq.~\eqref{eq:range-nrmse}, Table~\ref{tab:target-ranges}). '+rank_note+'}',
                  r'\label{tab:split-'+task+'}',
                  r'\begin{tabular}{@{}llrrrrr@{}}\toprule',
                  r' & & \multicolumn{5}{c}{NRMSE (\%) / NMAE (\%)}\\\cmidrule(l){3-7}',
                  'Target & Split & '+' & '.join(MODELS.values())+r'\\\midrule']
        for target in components:
            for split, split_label in SPLITS.items():
                cells = [SYMBOLS[target] if split=='train' else '',split_label]
                group = records.xs((task,target,split),level=('task','target','split'))
                assert set(group.index)==set(MODELS)
                assert group[['cases','observations','FEM_min','FEM_max']].nunique().eq(1).all()
                digits = 3 if forward or target in ['Sx','Sz'] else 2
                nrmse = format_comparison(group.range_NRMSE_percent, digits)
                nmae = format_comparison(group.range_NMAE_percent, digits)
                for model in MODELS:
                    cells.append(nrmse[model] + r'\,/\,' + nmae[model])
                lines.append(' & '.join(cells)+r'\\')
            if target!=components[-1]:
                lines.append(r'\addlinespace[1.5pt]')
        lines.extend([r'\bottomrule\end{tabular}',r'\end{papertable}',''])
    output.write_text('\n'.join(lines)+'\n',encoding='utf8')


def target_range_table(scores, data_dir, output):
    """Combine training extrema with the physical ranges used in the error tables."""
    per_target = scores.groupby(['task', 'target', 'split'])[['FEM_min', 'FEM_max']]
    assert per_target.nunique().eq(1).all().all()
    bounds = per_target.first()
    widths = (bounds.FEM_max - bounds.FEM_min).unstack('split')
    features = pd.concat([pd.read_csv(data_dir / (task + '_feature_ranges.csv')) for task in TARGETS])
    features = features[features.role.str.endswith('_target')].copy()
    features['target'] = features.channel.str.removeprefix('ln').replace({'U1':'Ux', 'U3':'Uz', 'R2':'Ry'})
    # The pooled accuracy tables express EA in MN. The channel audits use kN.
    features.loc[features.target.eq('EA'), ['physical_min', 'physical_max']] *= .001
    feature_bounds = features.groupby(['task', 'target', 'split']).agg(
        lo=('physical_min', 'min'), hi=('physical_max', 'max'),
        zlo=('network_min', 'min'), zhi=('network_max', 'max'))
    np.testing.assert_allclose(feature_bounds.loc[bounds.index, ['lo', 'hi']], bounds, rtol=5e-9, atol=1e-11)
    units = dict(Ux='mm', Uz='mm', Ry='mrad', EA='MN', EI=r'kN\,m$^2$',
                 KUx='kN/m', KUz='kN/m', KRy=r'kN\,m/rad', Sx='kN', Sz='kN')
    lines = [
        r'\begin{papertable}\centering\small\setlength{\tabcolsep}{4pt}',
        r'\caption{Training minima and maxima for each target in physical and network units. The final three columns give the physical range $D_y$ used to compute NRMSE and NMAE. Within each partition, $D_y$ is the largest eligible reference value for a target minus the smallest.}',
        r'\label{tab:target-ranges}',
        r'\begin{tabular}{@{}llrrrrr@{}}\toprule',
        r' & & \multicolumn{2}{c}{Training extrema (min, max)} & \multicolumn{3}{c}{Physical range $D_y$}\\',
        r'\cmidrule(lr){3-4}\cmidrule(l){5-7}',
        r'Task & Target (unit) & Physical & Network & Train & Validation & Test\\\midrule']
    for task, targets in [('forward', ('Ux', 'Uz', 'Ry')),
                          ('inverse', ('EA', 'EI', 'KUx', 'KUz', 'KRy', 'Sx', 'Sz'))]:
        if task == 'inverse':
            lines.append(r'\midrule')
        for i, target in enumerate(targets):
            row = feature_bounds.loc[task, target, 'train']
            cells = [task.capitalize() if i == 0 else '', f'{SYMBOLS[target]} ({units[target]})',
                     rf'\({row.lo:.3g},\, {row.hi:.3g}\)', rf'\({row.zlo:.3g},\, {row.zhi:.3g}\)']
            cells.extend(f'{widths.loc[(task, target), split]:.6g}' for split in SPLITS)
            lines.append(' & '.join(cells) + r'\\')
    lines.extend([r'\bottomrule\end{tabular}', r'\end{papertable}'])
    output.write_text('\n'.join(lines) + '\n', encoding='utf8')


def physics_table(data, output):
    rows = normalize(data).set_index('target',verify_integrity=True)
    assert len(rows)==10
    text = r'''For a reference value $y_i$ and prediction error $e_i$, the mean absolute error (MAE) gives the average error magnitude in physical units. The root mean square error (RMSE) has the same units and gives greater weight to large errors. Weighted percentage error (WPE) expresses the total absolute error as a percentage of the total absolute reference magnitude. The coefficient of determination $R^2$ compares the sum of squared prediction errors with the error from assigning the reference mean $\bar y$ to every observation. For $n$ eligible observations these measures are
\begin{align}
 {\rm MAE}&=\frac{1}{n}\sum_i |e_i|,& {\rm RMSE}&=\sqrt{\frac{1}{n}\sum_i e_i^2},\label{eq:physical-errors}\\
 {\rm WPE}&=100\frac{\sum_i|e_i|}{\sum_i|y_i|},& R^2&=1-\frac{\sum_i e_i^2}{\sum_i(y_i-\bar y)^2}.\label{eq:r2-wpe}
\end{align}
Perfect predictions give $R^2=1$. A prediction equal to the reference mean throughout gives $R^2=0$, because the two sums of squares are then equal. A negative value indicates a larger sum of squared errors than this constant prediction.

\begin{papertable}\centering\small
\setlength{\tabcolsep}{4pt}
\caption{Component accuracy of HHH+Phy on the held-out scaffolds. MAE and RMSE use the physical unit shown for each target. WPE, NMAE and NRMSE are percentages.}
\label{tab:physics-test-metrics}
\begin{tabular}{@{}llrrrrrr@{}}\toprule
Target & Unit & $R^2$ & MAE & RMSE & WPE & NMAE & NRMSE\\\midrule
'''
    units = {k:'mm' for k in ('Ux','Uz')} | dict(Ry='mrad',EA='MN',EI=r'kN\,m$^2$',KUx='kN/m',KUz='kN/m',KRy=r'kN\,m/rad',Sx='kN',Sz='kN')
    digits = {'Ux':3,'Uz':3,'Ry':3,'EA':3,'EI':3,'KUx':2,'KUz':3,'KRy':4,'Sx':5,'Sz':4}
    for task, targets in TARGETS.items():
        text += r'\multicolumn{8}{@{}l}{'+('Forward prediction (1,393 cases)' if task=='forward' else 'Inverse identification (1,418 cases)')+r'}\\'+'\n'
        for target in targets:
            row=rows.loc[target]
            d=digits[target]
            norm_d = 3 if target in ['Ux','Uz','Ry','Sx','Sz'] else 2
            cells=[SYMBOLS[target],units[target],f'{row.R2:.3f}',f'{row.MAE:.{d}f}',f'{row.RMSE:.{d}f}',f'{row.WPE_percent:.2f}',f'{row.range_NMAE_percent:.{norm_d}f}',f'{row.range_NRMSE_percent:.{norm_d}f}']
            text+=' & '.join(cells)+r'\\'+'\n'
        if task=='forward':
            text+=r'\midrule'+'\n'
    output.write_text(text+r'\bottomrule\end{tabular}'+'\n'+r'\end{papertable}'+'\n',encoding='utf8')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for arg in ('scores','tex'):
        p.add_argument(arg,type=Path)
    p.add_argument('--physics-data',type=Path)
    p.add_argument('--physics-tex',type=Path)
    p.add_argument('--target-ranges-tex',type=Path)
    args=p.parse_args()
    scores = pd.read_csv(args.scores)
    render(scores,args.tex)
    if args.target_ranges_tex is not None:
        target_range_table(scores, args.scores.parent, args.target_ranges_tex)
    if args.physics_data is not None:
        physics_table(pd.read_csv(args.physics_data), args.physics_tex or args.tex.with_name('physics_test_table.tex'))
