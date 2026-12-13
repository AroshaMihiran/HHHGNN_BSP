"""Build the manuscript tables directly from the empirical channel audit."""
from pathlib import Path
import math
import sys
import pandas as pd

work=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
df=pd.concat([pd.read_csv(work/(s+'_feature_ranges.csv')) for s in ['forward','inverse']],ignore_index=True)
df.to_csv(work/'encoder_ranges.csv',index=False,float_format='%.11g')
a=df.loc[df.split.eq('train')].groupby(['task','role','channel']).agg(
    lo=('physical_min','min'),hi=('physical_max','max'),zlo=('network_min','min'),zhi=('network_max','max'))

def num(v):
    if not v: return '0'
    v=float(f'{v:.3g}')
    e=math.floor(math.log10(abs(v)))
    if e>=5 or e<=-4:
        mantissa=f'{v/(10**e):.3g}'
        return ('' if mantissa=='1' else mantissa+r'\!\times\!')+r'10^{'+str(e)+'}'
    return f'{v:.3g}' if abs(v)<1000 else f'{round(v,2-e):,.0f}'.replace(',',r'\,')

def pair(lo,hi):
    return r'\('+num(lo)+(r',\, '+num(hi) if lo!=hi else '')+r'\)'

def row(task, role, channel, label, scale=1.):
    a0,b,c,d=a.loc[(task,role,channel)]
    return f'{label} & {pair(a0*scale,b*scale)} & {pair(c,d)}'+r'\\'

def texfile(name,lines):
    (work/name).write_text('\n'.join(lines)+'\n',encoding='utf-8')

common=[
    ('joint','X',r'\(X\) (m)'),('joint','Y',r'\(Y\) (m)'),('joint','Z',r'\(Z\) (m)'),
    ('beam','c_x',r'\(c_x\)'),('beam','c_y',r'\(c_y\)'),('beam','c_z',r'\(c_z\)'),
    ('beam','L',r'\(L\) (m)')]
fd=common[:3]+[('joint','load_sw',r'Self-weight (N)',1000.),('joint','load_wl',r'Working (kN)'),('joint','load_il',r'Impact (kN)')]+common[3:]+[
   ('beam','D',r'\(D\) (mm)',1000.),('beam','t',r'\(t\) (mm)',1000.),('beam','E',r'\(E\) (GPa)',1e-6),
   ('beam','A',r'\(A\) (mm\(^2\))',1e6),('beam','Iy',r'\(I_y\) (mm\(^4\))',1e12),
   ('beam','rho',r'\(w\) (kN/m\(^3\))'),('beam','EA_L',r'\(EA/L\) (MN/m)',.001),
   ('beam','EI_L',r'\(EI/L\) (kN\,m)'),('beam','EI_L2',r'\(EI/L^2\) (kN)'),
   ('beam','EI_L3',r'\(EI/L^3\) (kN/m)')]+[
   ('lashing','log1p_K'+k,r'\(K_{'+k+r'}\)') for k in ['Ux','Uy','Uz','Rx','Ry','Rz']]
idc=common[:3]+[('joint','u1',r'\(U_x\) (mm)',1000.),('joint','u3',r'\(U_z\) (mm)',1000.),('joint','r2',r'\(R_y\) (mrad)',1000.)]+common[3:]+[
    ('beam','D','Diameter slot'),('beam','eps',r'\(\epsilon\)'),('beam','psi',r'\(\psi\)'),
    ('beam','thI',r'\(\theta_I\) (rad)'),('beam','thJ',r'\(\theta_J\) (rad)'),
    ('lashing','dU1',r'\(\Delta U_x\) (mm)',1000.),('lashing','dU3',r'\(\Delta U_z\) (mm)',1000.),
    ('lashing','dR2',r'\(\Delta R_y\) (mrad)',1000.)]

targets=[('forward','forward_target','U1',r'\(U_x\) (mm)'),('forward','forward_target','U3',r'\(U_z\) (mm)'),
    ('forward','forward_target','R2',r'\(R_y\) (mrad)'),('inverse','member_target','lnEA',r'\(EA\) (kN)'),
    ('inverse','member_target','lnEI',r'\(EI\) (kN\,m\(^2\))'),
    ('inverse','lashing_target','lnKUx',r'\(K_{Ux}\) (kN/m)'),('inverse','lashing_target','lnKUz',r'\(K_{Uz}\) (kN/m)'),
    ('inverse','lashing_target','lnKRy',r'\(K_{Ry}\) (kN\,m/rad)'),
    ('inverse','force_target','Sx',r'\(S_x\) (kN)'),('inverse','force_target','Sz',r'\(S_z\) (kN)')]

main = r"""Individual forward training elements ranged from 0.20 to 2.65~m in length and from 37.2 to 99.5~mm in outside diameter. Their elastic moduli ranged from 3.33 to 15.7~GPa. After the platform loads were distributed to their supporting joints, the working-load channel reached 4.33~kN at a joint. The corresponding maximum equivalent-static impact force was 8.00~kN.

\begin{papertable}\centering\small
\caption{Ranges of the supervised training targets in physical units and at the network output. Each pair gives the minimum and maximum among eligible observations for that component. Inverse spring ranges combine the eligible connection types, each with its own fitted transformation.}
\label{tab:target-ranges}
\begin{tabular}{@{}llrr@{}}\toprule
Task & Quantity & Physical range & Network range\\\midrule""".splitlines()
for i, (task, role, ch, label) in enumerate(targets):
    if i == 3:
        main.append(r'\midrule')
    prefix = task.capitalize() if i in (0, 3) else ''
    main.append(prefix + ' & ' + row(task, role, ch, label))
main += r"""\bottomrule\end{tabular}
\end{papertable}""".splitlines()
texfile('training_ranges_main.tex', main)

appendix = r"""\section{Input ranges on the physical and network scales}
\label{ax:feature-ranges}
The inputs reflect the quantities available to each model. Forward prediction uses the three nodal loads, beam section properties and lashing stiffnesses. Inverse identification uses the observed joint movements and their differences along beams and across lashings. Table~\ref{tab:encoder-ranges} gives their bounds during training. The two tasks fit separate scaling constants, so the same physical limits can correspond to different network values. The accompanying channel data give observation counts, bounds and fitted transformations by relation type and partition.

\begin{papertable}
\centering
\caption{Minimum and maximum inputs for the training layouts. The physical column uses the units indicated for each channel, and the network column uses the transformations in \ref{ax:network}. Table~\ref{ax:attributes} identifies the channels and Eq.~\eqref{ax:descriptors} defines the beam deformation measures.}
\label{tab:encoder-ranges}
\small\setlength{\tabcolsep}{2.6pt}
\begin{minipage}[t]{.49\linewidth}\centering
\textit{Forward inputs}\par\smallskip
\begin{tabular}{@{}lll@{}}
\toprule
Channel & Physical & Network\\
\midrule""".splitlines()
appendix.extend(row('forward', *f) for f in fd)
appendix += r"""\bottomrule
\end{tabular}\end{minipage}\hfill
\begin{minipage}[t]{.49\linewidth}\centering
\textit{Inverse inputs}\par\smallskip
\begin{tabular}{@{}lll@{}}
\toprule
Channel & Physical & Network\\
\midrule""".splitlines()
appendix.extend(row('inverse', *f) for f in idc)
appendix += r"""\bottomrule
\end{tabular}\end{minipage}\par
\vspace{4pt}\begin{minipage}{\linewidth}\footnotesize
Joint restraint flags are 0 or 1. Only the lashing rigidity flags for $U_y$ and $U_z$ vary. The other four are zero. Translational spring stiffnesses are in kN/m and rotational stiffnesses in kN\,m/rad. A stiffness of $10^{10}$ denotes a tied direction. Each forward beam type has its own fitted scales, so the physical and network extrema may arise from different types. All three downward forces enter the forward network in kN. The inverse model fixes the diameter channel at zero. Directions and flags retain their input values, and span and whole-member groups carry membership and type labels.
\end{minipage}
\end{papertable}""".splitlines()
texfile('feature_ranges_appendix.tex', appendix)
