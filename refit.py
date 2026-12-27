"""Offline check of the external comparison, separate from both timers."""
import numpy as np
from scipy.optimize import root
from pathlib import Path
import sys,math,re,json,csv,shutil
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent/'bench'))
from evaluate import exact,save
from build import bonds,SIZES

@lru_cache(None)
def baseline(n,beta):
    b=beta/100.
    A=SIZES[n][1]
    z=np.arange(2**n)
    E=sum(1-2*(((z>>i)^(z>>j))&1) for i,j in bonds(n))
    ia=sum(((z>>v)&1)<<k for k,v in enumerate(A))
    weights=np.bincount(ia,weights=np.exp(-b*E))
    ln1=np.log(weights.sum())+b*b*len(bonds(n))
    ln2=np.log(weights@weights)+b*b*(2*len(bonds(n))+2*sum(i in A and j in A for i,j in bonds(n)))
    return ln1,ln2,2*ln1-ln2-exact(n,b)

def estimate(file,k,count):
    u=np.fromfile(file,dtype='<f8').reshape(-1,k)
    assert u.shape==(k*count,k) and np.isfinite(u).all() and (u<1.e299).any(axis=1).all()
    # Equal counts per rung. The intercept is immaterial. Set the hot one to zero.
    def eq(x):
        z=np.r_[0.,x][None,:]-u
        b=np.exp(z-z.max(1,keepdims=True))
        P=b/b.sum(1,keepdims=True)
        f=P.sum(0)/count-1.
        j=(np.diag(P.sum(0))-P.T@P)/count
        return f[1:],j[1:,1:]
    result=root(eq,np.zeros(k-1),jac=True,tol=1e-11)
    err=np.max(np.abs(result.fun))
    assert err<1.e-8,(file,err)
    return -result.x[-1],err

def analyze(group,out,k,count):
    rows=[]
    for p in sorted(group.glob('*/pt.json')):
        d=json.loads(p.read_text());n=d['n'];b=d['beta']
        a1,a2,bias=baseline(n,b)
        e=[estimate(p.with_name(f'renyi_samples_a{i}_r0.bin'),k,count) for i in [1,2]]
        z1=a1+e[0][0];z2=a2+e[1][0]
        s=2*z1-z2
        rows.append(dict(name=p.parent.name,s=d['S'],independent=s,difference=s-d['S'],anchor_bias=bias,
                         residual=max(r for _,r in e),lnz=z1,lng=z2))
    save(out,rows)
    print(group,len(rows),'max solver discrepancy %.4g anchor bias %.4g residual %.4g'%tuple(max(abs(r[key]) for r in rows) for key in ['difference','anchor_bias','residual']))
if __name__=='__main__':
    for name,k,count in [('short',8,192),('control',32,40),('long',32,40)]:
        analyze(Path('results/comparison')/name,Path('results/comparison')/(name+'_audit.csv'),k,count)
