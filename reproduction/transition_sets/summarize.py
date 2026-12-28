"""Evaluate complete equal-clock series, including all actual timer attempts."""
import csv,sys,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from models import cases,cuts

def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def analyze(series):
    main=series=='primary'
    confirm=series=='followup'
    labels=['mixed2','mixed3','mixed4','flux'] if main or confirm else ['hot','flux','cold','six','eight']
    modes=['word','pairs','endpoint','affine','lift','mix'] if main else ['word','affine','lift']
    R,budget,start=(64,1.5,81000000) if main else (40,2.5,91000000)
    if confirm:
        R,budget,start=80,1.5,103000000
        modes=['word','mix']
    repeat=series=='repeat8'
    if repeat:
        labels=['eight']
        R,budget,start=80,4.0,115000000
        modes=['word','pairs','affine','lift']
    control=series=='regroup'
    if control:
        labels=['eight']
        R,budget,start=80,4.0,127000000
        modes=['word','merged','blend','lift']
    final=series=='final8'
    if final:
        labels=['eight']
        R,budget,start=192,4.0,139000000
        modes=['blend','lift']
    ed={r['case']:r for r in read(Path('exact.csv'))}
    out=[];attempts=[];stats=[];raw=[]
    for j,c in enumerate(labels):
        n,a,b,phi=cases[c];base=dict(series=series,case=c,N=n,alpha=a,beta=b,phi=phi,seconds=budget)
        ref=ed[c]
        block=defaultdict(list)
        for i in range(R):
            file=Path(series)/f'{c}_{budget}_{i:03}.csv'
            group=read(file);attempts+=group
            good=[r for r in group if int(r['retained'])]
            assert sorted(r['method']for r in good)==sorted(modes) and sorted(int(r['pos']) for r in good)==list(range(len(modes)))
            for r in group:
                assert r['case']==c and int(r['run'])==i and float(r['budget'])==budget and int(r['seed'])==start+10000*j+103*i
                assert float(r['seconds'])>=budget and int(r['retained'])==(float(r['seconds'])<=1.01*budget and float(r['warm_seconds'])<=.11*budget)
                assert int(r['steps'])>0 and .1*budget<=float(r['warm_seconds'])
            for r in good:
                m=r['method'];bucket=[h for h in group if h['method']==m]
                assert bucket[-1]==r and [int(h['attempt']) for h in bucket]==list(range(len(bucket)))
                block[m].append(r)
                row=dict(r)
                for k in range(1,6):
                    logd=sum(np.log(2+i%2) for i in cuts[k])
                    num,den=float(r['re'+str(k)]),float(r['re0'])
                    row['S'+str(k)]=logd+(np.log(den)-np.log(num))/(a-1) if min(num,den)>0 else np.nan
                raw.append(row)
        rng=np.random.default_rng(start+j)
        boot=rng.integers(R,size=(100000 if confirm or repeat or control or final else 20000,R))
        for m in modes:
            rows=block[m]
            x=lambda k:np.array([float(r[k]) for r in rows])
            pooled=lambda k:x(k).sum()
            slow=int(pooled('slow'))
            clock=x('seconds')
            tracked=c.startswith('mixed') or c=='flux'
            timing=dict(wall_min=clock.min(),wall_max=clock.max(),wall_mean=clock.mean(),CPUmean=x('cpu').mean(),
                 mean_steps=x('steps').mean(),mean_warm=x('warm').mean(),retries=int(pooled('attempt')),
                 slow_runs=int(sum(x('slow')>0)) if slow>=0 else None,slow_blocks=slow if slow>=0 else None,
                 blocks=int(pooled('blocks')) if slow>=0 else None,accept=x('accept').mean(),
                 slow_accept=np.average(x('slow_accept'),weights=x('slow')) if slow>0 else None,
                 entries_per_sec=pooled('entries')/(clock-x('warm_seconds')).sum() if tracked else None,mean_odd=x('odd').mean() if tracked else None,
                 max_odd_steps=int(x('longest').max()) if tracked else None,seam=x('seam').mean() if slow>=0 else None)
            for k in range(1,6):
                estimates=np.asarray([r['S'+str(k)] for r in raw if r['case']==c and r['method']==m])
                assert len(estimates)==R
                truth=float(ref['S'+str(k)])
                e=estimates-truth
                err=np.sqrt((e**2).mean());draw=np.sqrt((e[boot]**2).mean(1))
                bias=e.mean();se=e.std(ddof=1)/np.sqrt(R)
                ratio=lambda v:np.quantile(v,[.025,.975])
                if m==modes[0]:
                    if k==1:word={}
                    word[k]=(err,draw)
                gain=word[k][0]/err;lo,hi=ratio(word[k][1]/draw)
                tail=.00625 if confirm else .0125
                lower,upper=np.quantile(word[k][1]/draw,[tail,1-tail]) if confirm or repeat else (None,None)
                L,H=ratio(draw)
                data=dict(**base,method=m,cut=k,subset='+'.join(map(str,cuts[k])),runs=R,unresolved=int(np.sum(~np.isfinite(e))),exact=truth,
                  mean=estimates.mean(),bias=bias,SE=se,z=bias/se,rmse=err,rmse_lo=L,rmse_hi=H,baseline=modes[0],baseline_over_method=gain,word_over_method=None if final else gain,lo=lo,hi=hi,bonf_lo=lower,bonf_hi=upper,
                  pooled_phase=pooled('re'+str(k))/pooled('p'+str(k)),**timing)
                stats.append(data)
                if k==2:
                    out.append(data)
                    rate=round(timing["entries_per_sec"],2) if tracked else "NA"
                    print(f'{c:7} {m:8} rmse {err:.5f} bias {bias:+.5f} gain {gain:.3f} [{lo:.3f},{hi:.3f}] entries/s {rate} slow {timing["slow_runs"]}')
    save(Path(series+'_runs.csv'),raw);save(Path(series+'_summary.csv'),out);save(Path(series+'_allcuts.csv'),stats)
    print(series,len(attempts),'attempts',len(raw),'retained, max overshoot %',100.*(max(float(r['seconds']) for r in raw)/budget-1))
    print('unresolved across all cuts',sum(r['unresolved'] for r in stats))
    print('max absolute standardized bias (primary cut)',max(abs(r['z']) for r in out))
if __name__=='__main__':
    for s in sys.argv[1:] or ['primary','sensitivity','followup','repeat8','regroup','final8']:analyze(s)
