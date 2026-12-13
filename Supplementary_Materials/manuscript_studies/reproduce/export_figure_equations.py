"""Extract the vector equations used in the beam/lashing and training objective drawings."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ast
import csv
import re
import argparse
from export_equations import write_equation

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--tectonic',default='tectonic')
p.add_argument('--offline',action='store_true')
args=p.parse_args()
args.output=args.output.resolve()
args.output.mkdir(parents=True,exist_ok=True)
drawing='reproduce/fem_idealization.py'
tree=ast.parse((args.source/drawing).read_text('utf8'))
matrix=next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n,ast.Assign) and
            any(isinstance(k,ast.Name) and k.id=='beam_matrix' for k in n.targets))
def as_matrix(rows):
    return r'\begin{bmatrix}'+r'\\'.join('&'.join(v.replace('−','-') for v in row) for row in rows)+r'\end{bmatrix}'
entries=[
    ('F04',drawing,'beam-matrix',r'\boldsymbol{K}_{\mathrm{beam}}='+as_matrix(matrix)),
    ('F04',drawing,'beam-coefficients-abc',r'a=EA/L,\quad b=12s,\quad c=6Ls'),
    ('F04',drawing,'beam-coefficients-de',r'd=(4+\phi)L^2s,\quad e=(2-\phi)L^2s'),
    ('F04',drawing,'beam-shear-parameter',r's=EI/[(1+\phi)L^3],\quad \phi=12EI/(\kappa GA L^2)'),
    ('F04',drawing,'lashing-matrix',r'\boldsymbol{K}_{\mathrm{link}}='+as_matrix([[r'\boldsymbol{D}',r'-\boldsymbol{D}'],[r'-\boldsymbol{D}',r'\boldsymbol{D}']])),
    ('F04',drawing,'spring-diagonal',r'\boldsymbol{D}=\operatorname{diag}(K_{Ux},K_{Uy},K_{Uz},K_{Rx},K_{Ry},K_{Rz})')]
drawing='reproduce/training_objectives.py'
formulas=dict.fromkeys(v for n in ast.walk(ast.parse((args.source/drawing).read_text('utf8'))) if isinstance(n,ast.Constant) and isinstance(n.value,str) for v in re.findall(r'\$([^$\r\n]+)\$',n.value) if '=' in v)
for v in formulas:
    if v.startswith("I_"):name="section-moments"
    elif v.startswith("S_z=-("):name="loaded-joint-force"
    elif v.startswith("S_z=-"):name="putlog-net-vertical-force"
    elif v.startswith(r"\mathbf{a}"):name="joint-end-actions"
    elif r"\hat{\mathbf{K}}" in v:name="inverse-equilibrium"
    else:
        assert r"\mathbf{K}" in v and "r_z" in v
        name="forward-equilibrium"
    entries.append(('F06',drawing,name,v.replace(r'\mathbf{', r'\boldsymbol{')))
with ThreadPoolExecutor(max_workers=3) as pool:
    rows=list(pool.map(write_equation,[(Path(d),(None,'equation',v),n,['figure:'+t],args) for n,d,t,v in entries]))
with (args.output/'figure_equations.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f);w.writerow(['figure','expression','reproduction_source','editable_TeX','vector_PDF','outlined_SVG']);w.writerows(rows)
print(len(rows),'figure equations')

