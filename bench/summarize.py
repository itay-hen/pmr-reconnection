"""One row per method and geometry. Check timer integrity and run counts."""
import sys,csv,json,math
from pathlib import Path
import numpy as np
from evaluate import save
def table(folder):
    results=[]
    for label,keys in [('control',[7]),('long',[1,4,6]),('short',list(range(9)))]:
        base=folder/label
        with open(base/'summary.csv') as f:rows=list(csv.DictReader(f))
        assert len(rows)==len(keys)
        with open(base/'estimates.csv') as f:trials=list(csv.DictReader(f))
        for z in rows:
            n=int(z['n']);b=float(z['beta'])
            samples=[r for r in trials if int(r['n'])==n and float(r['beta'])==b]
            count=12 if label=='short' else 8
            assert sorted(int(r['i']) for r in samples)==list(range(count))
            K=8 if label=='short' else 32
            for r in samples:
                d=base/f"n{n}_b{b}_{int(r['i']):02d}"
                pt=json.loads((d/'pt.json').read_text())
                assert abs(pt['seconds']+pt['excluded']-pt['wall'])<2.,d
                assert (pt['rc']==0)==(0<=pt['S']<=(n//2)*math.log(2)),d
                for k in (['graph','cycle','word'] if K==8 else ['graph','cycle']):
                    meta=json.loads((d/(k+'.json')).read_text())
                    assert meta['seed']==pt['seed']+dict(graph=4440000,cycle=6660000,word=2220000)[k]
                    assert abs(meta['target']-pt['seconds'])<1.e-7
                    assert abs(meta['seconds']/pt['seconds']-1)<=.01, (d,k,'Repeat the timed run after a clock interruption.')
            for k in (['pt','word','cycle','graph'] if K==8 else ['pt','cycle','graph']):
                def val(field):return float(z[k+'_'+field])
                results.append(dict(N=n,beta=b,n_A=n//2,rungs=K,runs=count,method=k,ED_S2=float(z['exact']),
                    target_seconds_median=float(z['seconds']),target_seconds_min=float(z['minseconds']),target_seconds_max=float(z['maxseconds']),
                    max_time_mismatch_percent=0 if k=='pt' else 100*val('over'),
                    mean_estimate=float(z['exact'])+val('bias'),bias=val('bias'),std=val('std'),rmse=val('rmse'),
                    rmse_low95=val('lo'),rmse_high95=val('hi'),
                    pt_over_direct_rmse=1 if k=='pt' else val('gain'),ratio_low95=1 if k=='pt' else val('gainlo'),
                    ratio_high95=1 if k=='pt' else val('gainhi'),closer_than_pt='' if k=='pt' else int(z[k+'_closer']),
                    pt_unphysical=int(z['out']),pt_below_warmup_target=sum(int(r['minwarm'])<K*10 for r in samples),
                    pt_warm_roundtrips_per_replica_min=float(z['warmmin'])/K))
    save(folder/'benchmark_v32.csv',results)
    print('Validated',len(results),'method and parameter combinations.')
if __name__=='__main__':table(Path(sys.argv[1]))
