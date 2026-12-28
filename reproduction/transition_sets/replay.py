"""Post hoc diagnostic on the longer eight-site confirmation. Never changes a timer."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, csv,subprocess as sp
from summarize import read,save
def one(r):
    vals=sp.check_output(['./replay',r['method'],r['seed'],r['warm'],r['steps']],text=True).strip().split(',')
    x,y,f,entries,switches,longest=map(float,vals)
    assert abs(x-float(r['re0']))<1e-12 and abs(y-float(r['re2']))<1e-12
    e=np.log(9)+np.log(x/y)/2-ref
    return dict(method=r['method'],seed=r['seed'],steps=r['steps'],error=e,occupation=f,entries=int(entries),changes=int(switches),longest=int(longest))
if __name__=='__main__':
    ref=float(next(r for r in read(Path('exact.csv'))if r['case']=='eight')['S2'])
    rows=[r for p in sorted(Path('repeat8').glob('*.csv'))for r in read(p) if int(r['retained']) and r['method']!='pairs']
    assert len(rows)==240
    with ThreadPoolExecutor(max_workers=10) as pool:
        result=list(pool.map(one,rows))
    save(Path('sectors.csv'),result)
    for m in ['word','affine','lift']:
        a=[r for r in result if r['method']==m]
        print(m,'worst',max(a,key=lambda x:abs(x['error'])))
        fields=lambda k:np.array([r[k] for r in a])
        print('no changes',sum(fields('changes')==0),'median',np.median(fields('changes')),'occupancy',fields('occupation').mean(),'correlation',np.corrcoef(fields('occupation'),fields('error'))[0,1])
