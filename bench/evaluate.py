"""Independent dense traces, measured budgets and paired resampling of whole jobs."""
import numpy as np
import csv,json,sys,math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from build import GRID,SIZES,bonds
@lru_cache(None)
def spectrum(n):
    # Build Pauli exchange in the physical basis as 2 SWAP - I.
    states=np.arange(1<<n)
    h=-len(bonds(n))*np.eye(1<<n)
    for i,j in bonds(n):
        diff=((states>>i)^(states>>j))&1
        h[states^(diff<<i)^(diff<<j),states]+=2.
    return np.linalg.eigh(h)

@lru_cache(None)
def exact(n,b):
    E,V=spectrum(n)
    w=np.exp(-b*(E-E.min()))
    rho=(V*(w/w.sum()))@V.T
    cut=SIZES[n][1]
    axes=[n-1-i for i in cut]; axes.extend(i for i in range(n) if i not in axes)
    r=rho.reshape([2]*(2*n)).transpose(axes+[i+n for i in axes])
    d=1<<len(cut)
    a=np.einsum('abcb->ac',r.reshape(d,-1,d,len(rho)//d))
    assert abs(np.trace(a)-1.)<1.e-11
    return -np.log(np.sum(a*a))

def read(root,modes):
    data=defaultdict(list)
    for f in sorted(root.glob('*/pt.json')):
        x=json.loads(f.read_text())
        n,b=x['n'],x['beta'];ref=exact(n,b)
        assert x['zeros']==[0,0] and x['converged']==2 and max(x['q'])<500
        r=dict(n=n,beta=b,i=x['i'],pt=x['S'],seconds=x['seconds'],exact=ref,
               minwarm=min(x['warm']),mintrips=min(x['trips']),flag=x['rc'])
        for mode in modes:
            src=f.with_name(mode+'.csv')
            if not src.exists():break
            with src.open() as fp:rows=list(csv.DictReader(fp))
            if not rows:break
            final={k:float(v) for k,v in rows[-1].items()}
            if final['seconds']<x['seconds']:break
            r[mode]=final['S']
            if not math.isfinite(r[mode]):raise RuntimeError(f'unresolved endpoint {src}')
            assert abs(.35*(n//2)-np.log(final['y']/final['x'])-r[mode])<1.e-10
            r[mode+'_seconds']=final['seconds']
            r[mode+'_count']=int(final['count'])
            r[mode+'_weight']=final['weight']/final['count']
        else:data[n,b].append(r)
    return data

def save(root,rows):
    with root.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def analyze(folder,modes,trial=False):
    data=read(folder,modes)
    lines=[];rep=[]
    for (n,b),sample in sorted(data.items()):
        R=len(sample)
        if R<2:continue
        ref=exact(n,b);x=lambda k:np.array([r[k] for r in sample])
        draw=np.random.default_rng(51928+GRID.index((n,b))).integers(0,R,(20000,R))
        rep.extend(sample)
        m=dict(n=n,beta=b,reps=R,exact=ref,seconds=np.median(x('seconds')),minseconds=min(x('seconds')),maxseconds=max(x('seconds')),
            out=int(x('flag').sum()),warmmin=min(x('minwarm')),warmmedian=np.median(x('minwarm')),tripsmin=min(x('mintrips')))
        for k in ['pt',*modes]:
            err=x(k)-ref
            mse=err**2
            rmse=np.sqrt(mse.mean())
            boot=np.sqrt(mse[draw].mean(axis=1))
            lo,hi=np.quantile(boot,[.025,.975])
            m[k+'_rmse']=rmse
            m[k+'_bias']=err.mean()
            m[k+'_std']=err.std(ddof=1)
            m[k+'_lo']=lo;m[k+'_hi']=hi
            if k=='pt':orig=boot
            else:
                ratio=orig/boot
                m[k+'_gain']=m['pt_rmse']/rmse
                m[k+'_gainlo'],m[k+'_gainhi']=np.quantile(ratio,[.025,.975])
                m[k+'_over']=max(x(k+'_seconds')/x('seconds')-1.)
                m[k+'_closer']=int((abs(err)<abs(x('pt')-ref)).sum())
                m[k+'_weight']=x(k+'_weight').mean()
        lines.append(m)
        print(n,b,R,'exact %.5f t %.2f PT %.5f'%(ref,m['seconds'],m['pt_rmse']),
              *[k+' %.5f (%+.4f) gain %.1f [%.1f,%.1f]'%(m[k+'_rmse'],m[k+'_bias'],m[k+'_gain'],m[k+'_gainlo'],m[k+'_gainhi']) for k in modes],
              'flags',m['out'],'warm',m['warmmin'])
    if not trial:
        assert len(rep)==len(list(folder.glob('*/pt.json')))>0
        save(folder/'estimates.csv',rep);save(folder/'summary.csv',lines)
    return lines
if __name__=='__main__':
    analyze(Path(sys.argv[1]),[x for x in sys.argv[2:] if x!='--trial'] or ['graph','word'],'--trial' in sys.argv)
