"""Graph probabilities on a PMR-DD Metropolis trajectory and square-lattice control."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,subprocess,sys
from analyze import jk,ed,fermion
import numpy as np
settings={
 'h32':('h32',9,2,4,0,1.5,.2),
 'open2':('open',64,2,32,1,1,.23),
 'open3':('open',64,3,32,1,1,.40),
 'square':('square',64,2,32,0,1,.115)
}
def run(exe,out):
    out.mkdir(exist_ok=False)
    def worker(job):
        c,mode,i=job
        seed=440400+12000*list(settings).index(c)+6000*(mode=='exact')+103*i
        args=[*settings[c],mode,4096,64,512,seed]
        with open(out/f'{c}_{mode}_{i:02}.csv','w') as f:
            subprocess.run([exe,*map(str,args)],stdout=f,check=True)
        return [c,mode,i,seed]
    jobs=[(c,mode,i) for c in settings for mode in (['weighted','exact'] if c=='square' else ['weighted']) for i in range(12)]
    with ThreadPoolExecutor(max_workers=4) as pool, open(out/'runs.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['case','mode','run','seed'])
        for r in pool.map(worker,jobs):
            w.writerow(r);f.flush()
            if r[2]==11:print(r,flush=True)

def analyze(out):
    with open(out/'summary.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('case mode alpha k S SE reference raw_S raw_SE weight weight_SE half_z start_z acc q'.split())
        for c,(kind,n,a,m,h,b,s) in settings.items():
            ref=ed(kind,n,a,m,h,b) if kind=='h32' else fermion(n,a,m,h,b) if kind=='open' else np.full(m,np.nan)
            for mode in (['weighted','exact'] if c=='square' else ['weighted']):
                x=np.stack([np.loadtxt(out/f'{c}_{mode}_{i:02}.csv',delimiter=',',skiprows=1) for i in range(12)])
                assert x.shape==(12,64,5+2*(m+1))
                raw=x[:,:,5:m+6];p=x[:,:,m+6:]
                np.testing.assert_allclose(raw.sum(2),1.,atol=1e-12)
                if mode == 'weighted':
                    assert np.ptp(p.sum(2)) > 1.e-9, 'missing DD weight'
                else:
                    np.testing.assert_allclose(p.sum(2), 1., atol=1.e-12)
                V=p.mean(1);wt=V.sum(1);mean=wt.mean();err=wt.std(ddof=1)/np.sqrt(12)
                u,t=jk(raw.mean(1),a,s);val,se=jk(V,a,s)
                z1,e1=jk(V[::2],a,s);z2,e2=jk(V[1::2],a,s)
                A,B=[r.mean(1) for r in np.split(p,2,axis=1)]
                def loo(r):
                    v=r.sum(0)-r
                    return -np.log(v[:,1:]/v[:,:1])/(a-1)
                with np.errstate(invalid='ignore',divide='ignore'):
                    dz=(jk(A,a,s)[0]-jk(B,a,s)[0])/((loo(A)-loo(B)).std(0)*np.sqrt(11))
                    start=(z1-z2)/np.hypot(e1,e2)
                if kind!='open':
                    assert abs(val[0]-np.log(2))<1e-11
                    se[0]=0.;start[0]=dz[0]=np.nan
                for k in range(m):
                    w.writerow([c,mode,a,k+1,val[k],se[k],ref[k],u[k],t[k],mean,err,dz[k],start[k],x[:,:,1].mean(),x[:,:,4].mean()])
                print(c,mode,'weighted or conditional',val[-1],se[-1],'raw',u[-1],t[-1],'ref',ref[-1],'weight',mean,err,'split',dz[-1],start[-1])
if __name__=='__main__':
    out=Path(sys.argv[1])
    if len(sys.argv)>2:run(str(Path(sys.argv[2]).resolve()),out)
    analyze(out)
