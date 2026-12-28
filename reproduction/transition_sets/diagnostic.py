"""Combine results and check the dependence on the worst direct trajectory."""
from pathlib import Path
from summarize import read,save
import numpy as np
sectors=read(Path('sectors.csv'))
def error(series,method):
    rows=read(Path(series+'_runs.csv'))
    s=next(float(r['S2']) for r in read(Path('exact.csv')) if r['case']=='eight')
    return {int(r['seed']):float(r['S2'])-s for r in rows if r['method']==method}
base=error('repeat8','word')
drop=max(base,key=lambda k:abs(base[k]))
rmse=lambda a:np.sqrt(np.mean(np.square(a)))
out=[]
for name in ['word','affine','lift']:
    d=[r for r in sectors if r['method']==name]
    a=error('repeat8',name)
    assert a.keys()==base.keys()=={int(r['seed']) for r in d}
    x=lambda k:np.array([float(r[k])for r in d])
    np.testing.assert_allclose(x('error'),[a[int(r['seed'])] for r in d],atol=1.e-12,rtol=0)
    e=x('error');q=x('occupation');z=x('changes')
    out.append(dict(method=name,n=len(d),constant=int(sum(z==0)),min_changes=min(z),median_changes=np.median(z),max_changes=max(z),
        mean_occupation=q.mean(),min_occupation=q.min(),max_occupation=q.max(),corr=np.corrcoef(q,e)[0,1],
        median_abs_error=np.median(abs(e)),rmse=rmse(e),drop_direct_seed=drop,
        sensitivity_rmse=rmse([v for k,v in a.items() if k!=drop])))
save(Path('sector_stats.csv'),out)
def control():
    gen=np.random.default_rng(127000000)
    boot=gen.integers(80,size=(100000,80))
    d={m:error('regroup',m)for m in ('word','lift','merged','blend')}
    v=lambda m:np.array([d[m][i] for i in sorted(d['word'])])
    ratios=[]
    for m in ['word','merged','blend']:
        a,b=v(m),v('lift')
        lo,hi=np.quantile(np.sqrt((a[boot]**2).mean(1)/(b[boot]**2).mean(1)),[.0125,.9875])
        ratios.append(dict(method=m,rmse=rmse(a),median_abs=np.median(abs(a)),lift_rmse=rmse(b),
              lift_median_abs=np.median(abs(b)),direct_over_lift=rmse(a)/rmse(b),lo975=lo,hi975=hi))
    save(Path('control_ratios.csv'),ratios)
    print(*ratios,sep='\n')
series=['primary','sensitivity','followup','repeat8','regroup','final8']
if Path('regroup_summary.csv').exists():
    control()
    ratios={r['method']:r for r in read(Path('control_ratios.csv'))}
    stats=[]
    for s in series:
        for r in read(Path(s+'_allcuts.csv')):
            key=r['case'],int(r['cut'])
            if s=='followup':
                main=key in [('mixed4',3),('mixed3',5),('mixed4',5),('flux',5)]
            else:main=int(r['cut'])==2
            if main or int(r['cut'])==2 or s=='final8':
                r['planned_cut']=int(main)
                v=ratios.get(r['method'],{}) if s=='regroup' else {}
                r['control_over_lift']=v.get('direct_over_lift')
                r['control_lo975']=v.get('lo975')
                r['control_hi975']=v.get('hi975')
                stats.append(r)
    save(Path('transition_sets_v38.csv'),stats)
    a=[r for r in stats if int(r['cut'])==2]
    print('runs',sum(int(r['runs']) for r in a),'retried attempts',sum(int(r['retries']) for r in a),
          'max overrun',max(float(r['wall_max'])/float(r['seconds'])-1 for r in a))
    print('mean CPU',[(m,round(np.mean([float(r['CPUmean']) for r in a if r['series']=='primary' and r['method']==m]),4)) for m in ['word','pairs','endpoint','affine','lift','mix']])
