"""Independent confirmation of both DD measurements on the open chain."""
import csv,sys,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from analyze import jk,fermion
from weighted import settings

def run(exe,out,orders,base):
    out.mkdir(exist_ok=False)
    def worker(pair):
        a,i=pair
        seed=base+12000*(a-2)+103*i
        args=[*settings['open'+str(a)],'weighted',8192,128,512,seed]
        with open(out/f'open{a}_{i:02}.csv','w') as f:
            subprocess.run([exe,*map(str,args)],stdout=f,check=True)
        return [a,i,seed]
    with ThreadPoolExecutor(max_workers=4) as pool, open(out/'runs.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['alpha','run','seed'])
        for r in pool.map(worker,[(a,i) for a in orders for i in range(24)]):
            w.writerow(r);f.flush()
            if r[1]==23:print(r,flush=True)

def analyze(out,orders):
    with open(out/'summary.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('case mode alpha k S SE reference raw_S raw_SE weight weight_SE half_z start_z acc q'.split())
        for a in orders:
            c='open'+str(a)
            kind,n,_,m,h,b,s=settings[c]
            ref=fermion(n,a,m,h,b)
            x=np.stack([np.loadtxt(out/f'{c}_{i:02}.csv',delimiter=',',skiprows=1) for i in range(24)])
            assert x.shape==(24,128,5+2*(m+1))
            raw=x[:,:,5:m+6];p=x[:,:,m+6:]
            np.testing.assert_allclose(raw.sum(2),1.,atol=1e-12)
            V=p.mean(1);wt=V.sum(1);mean=wt.mean();err=wt.std(ddof=1)/np.sqrt(len(V))
            assert 1.e-10<err and abs(mean-1)<6*err
            u,t=jk(raw.mean(1),a,s);val,se=jk(V,a,s)
            z1,e1=jk(V[::2],a,s);z2,e2=jk(V[1::2],a,s)
            A,B=[r.mean(1) for r in np.split(p,2,axis=1)]
            def loo(r):
                v=r.sum(0)-r
                return -np.log(v[:,1:]/v[:,:1])/(a-1)
            dz=(jk(A,a,s)[0]-jk(B,a,s)[0])/((loo(A)-loo(B)).std(0)*np.sqrt(len(V)-1))
            start=(z1-z2)/np.hypot(e1,e2)
            for k in range(m):
                w.writerow([c,'weighted',a,k+1,val[k],se[k],ref[k],u[k],t[k],mean,err,dz[k],start[k],x[:,:,1].mean(),x[:,:,4].mean()])
            print(c,'weighted',val[-1],se[-1],'raw',u[-1],t[-1],'ref',ref[-1],'weight',mean,err,'split',dz[-1],start[-1])
if __name__=='__main__':
    out=Path(sys.argv[1])
    repeat='--repeat3' in sys.argv
    args=[x for x in sys.argv[2:] if x!='--repeat3']
    orders=[3] if repeat else [2,3]
    if args:run(str(Path(args[0]).resolve()),out,orders,1284000 if repeat else 880200)
    analyze(out,orders)
