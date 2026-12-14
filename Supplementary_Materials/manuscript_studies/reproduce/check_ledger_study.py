"""Check Figures 12–15 by model.

Run with the path to Ledger_study/data. An optional second argument is a CSV
output path. Every row in that export summarizes one model, task and mesh.
"""
from pathlib import Path
import sys,csv,math,collections,statistics as st
root=Path(sys.argv[1])
def read(name):return list(csv.DictReader((root/name).read_text('utf8').splitlines()))
m=read("ledger_metrics.csv")
z=read("ledger_profiles.csv")
l=read("ledger_points.csv")
e=read("ledger_ei_profiles.csv")
models=['GNN','H','HH','HHH','HHH+Phy']
meshes=range(10)
native=[float(r['uz_ref_mm']) for r in z if r['k']=='0' and r['task']=='forward' and r['model']=='GNN']
scale=max(native)-min(native)
output={}
def check(table, key, column,printtable=True):
    assert len(table)==50
    print("\n",key,column)
    data={}
    rank={}
    for k in meshes:
        row={r['model']:float(r[column]) for r in table if int(r['k'])==k}
        assert len(row)==5
        data[k]=row
        rank[k]=sorted(row,key=row.get)
        for name in models:
            output.setdefault((key,k,name),{}).update({column:row[name],column+"_rank":rank[k].index(name)+1})
        if printtable:print(k,*[f"{row[name]:10.5g}" for name in models],','.join(rank[k]))
    print("model 1st 2nd 3rd 4th 5th min mean med max")
    for name in models:
        scores=[data[k][name] for k in meshes]
        print(name,*[sum(rank[k][j]==name for k in meshes) for j in range(5)],*[f'{f(scores):.5g}' for f in [min,st.mean,st.median,max]])
    return data
for task in ['forward','inverse']:
    ledger=[r for r in m if r['task']==task and r['span']=='all']
    check(ledger,task,"nrmse_pct")
    check(ledger,task,"eq_loss")
    groups=[]
    for r in ledger:
        rows=sorted([x for x in z if x['task']==task and x['model']==r['model'] and x['k']==r['k']],key=lambda x:float(x['x_m']))
        assert len(rows)==41+9*int(r['k'])
        err=[float(x['error_mm']) for x in rows]
        assert all(math.isclose(float(x['uz_pred_mm'])-float(x['uz_ref_mm']),v,abs_tol=1e-10) for x,v in zip(rows,err))
        assert math.isclose(math.sqrt(st.mean(x*x for x in err)),float(r['rmse_mm']),rel_tol=1e-6)
        assert math.isclose(100*math.sqrt(st.mean(x*x for x in err))/scale,float(r['nrmse_pct']),rel_tol=1e-6)
        differences=[v-u for u,v in zip(err,err[1:])]
        original=[float(x['error_mm']) for x in rows if x['original']=='True']
        values=dict(k=r['k'],model=r['model'],task=task,at_J497=abs(next(float(x['error_mm']) for x in rows if x['joint_id']=='J497')),max_error=max(map(abs,err)),max_step=max(map(abs,differences)),total_variation=sum(map(abs,differences)),original_tv=sum(abs(v-u) for u,v in zip(original,original[1:])),span_min=min(err),span_max=max(err))
        groups.append(values)
    check(groups,task,"at_J497")
    for col in ['max_error','max_step','total_variation','original_tv']:check(groups,task,col,printtable=task=='forward')
    if task=='inverse':check(ledger,task,'ei_relative_rms_pct')
for r in l:
    assert r['joint']=='J1069' and r['lashing']=='L29'
    for target in ('kz','fz'):
        predicted=float(r[target+'_pred'])
        true=float(r[target+'_true'])
        assert math.isclose(abs(predicted/true-1)*100,float(r[target+'_abs_error_pct']),abs_tol=1e-4)
for s in ['kz_abs_error_pct','fz_abs_error_pct']:check(l,'inverse',s)
ei=collections.Counter()
for k in meshes:
    best=[]
    for span in ['all',*range(1,10)]:
        a={r['model']:float(r['ei_relative_rms_pct']) for r in m if r['task']=='inverse' and r['span']==str(span) and r['k']==str(k)}
        assert len(a)==5
        for name in models:
            rows=[r for r in e if int(r['k'])==k and (span=='all' or int(r['span'])==span) and r['model']==name]
            weights=[float(r['x1_m'])-float(r['x0_m']) for r in rows]
            truth=[float(r['ei_ref_knm2']) for r in rows]
            err=[y-float(r['ei_pred_knm2']) for y,r in zip(truth,rows)]
            rms=lambda ys: math.sqrt(sum(w*y**2 for w,y in zip(weights,ys))/sum(weights))
            assert math.isclose(100*rms(err)/rms(truth),a[name],rel_tol=5e-6)
        if span!='all':best.append(min(a,key=a.get))
    ei.update(best)
    for name in models:
        output['inverse',k,name]['spans_with_lowest_ei_error']=best.count(name)
    print('EI',k,*best)
print("All 90 pairs",ei)
if len(sys.argv)>2:
    columns=list(dict.fromkeys(column for row in output.values() for column in row))
    with Path(sys.argv[2]).open('w',encoding='utf8',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=['task','k','model',*columns])
        writer.writeheader()
        for (task,k,name),values in output.items():
            writer.writerow(dict(task=task,k=k,model=name,**values))

