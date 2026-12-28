"""Independent thermal references and whole-run jackknife at fixed parameters."""
from run import plan
import csv,sys
from pathlib import Path
import numpy as np
from functools import lru_cache

@lru_cache(None)
def spectra(kind,n,h):
    # Original basis (including signs of the original Heisenberg model).
    if kind=='h32':
        edges=[(i,j) for i in range(9) for j in range(i+1,9)
               if j-i==3 or (j-i==1 and i//3==j//3)]
    else:
        edges=[(i,i+1) for i in range(n-1)]
        if kind=='ring':edges.append((n-1,0))
    H=np.zeros((1<<n,1<<n))
    for x in range(1<<n):
        for i,j in edges:
            eq=((x>>i)^(x>>j))&1==0
            H[x,x]+=(1 if eq else -1)*(1 if kind=='h32' else -1)
            if kind=='h32' and not eq:H[x^(1<<i)^(1<<j),x]+=2
        for i in range(n):H[x^(1<<i),x]-=h
    return np.linalg.eigh(H)

def ed(kind,n,a,m,h,b):
    E,V=spectra(kind,n,h)
    d=np.exp(-b*(E-E[0]))
    rho=(V*(d/d.sum()))@V.T
    order=([0,1,3,4] if kind=='h32' else list(range(m)))
    s=[]
    for k in range(1,m+1):
        axes=[n-1-i for i in order[:k]]
        axes.extend(i for i in range(n) if i not in axes)
        tensor=rho.reshape([2]*(2*n)).transpose(axes+[n+i for i in axes])
        red=np.einsum('abcb->ac',tensor.reshape(2**k,2**(n-k),2**k,2**(n-k)))
        s.append(np.log((np.linalg.eigvalsh(red)**a).sum())/(1-a))
    return np.array(s)

def fermion(n,a,m,h,b):
    M=h*np.eye(n)-np.eye(n,k=-1)
    left,sv,right=np.linalg.svd(M)
    Q=(left*np.tanh(b*sv))@right
    s=[]
    for k in range(1,m+1):
        v=np.linalg.svd(Q[:k,:k],compute_uv=False)
        s.append(np.log(((1+v)/2)**a+((1-v)/2)**a).sum()/(1-a))
    return np.array(s)
def jk(mat,a,sl):
    # rows = independent run means, columns = k from 0 to m
    f=lambda x: (np.arange(1,mat.shape[1])*sl-np.log(x[...,1:]/x[...,:1]))/(a-1)
    p=mat.mean(0)
    if not (p>0).all():raise ValueError('missing support')
    loo=(mat.sum(0)-mat)/(len(mat)-1)
    if not (loo>0).all():raise ValueError('missing jackknife support')
    return f(p),np.std(f(loo),axis=0)*np.sqrt(len(mat)-1)
def main(folder):
    for a,h,b in [(2,1.,1.),(3,.6,.4),(2,.7,3.)]:
        np.testing.assert_allclose(fermion(8,a,8,h,b),ed('open',8,a,8,h,b),rtol=0,atol=1e-11)
    print('8-site fermion vs ED passed for all prefixes (3 cases).')
    with open(folder/'runs.csv') as f:
        groups={}
        for r in csv.DictReader(f):
            groups.setdefault((r['case'],r['mode']),[]).append(int(r['run']))
    with open(folder/'summary.csv' ,'w',newline='') as out:
        w=csv.writer(out)
        w.writerow('case mode alpha beta k reference S SE z raw_S raw_SE half_drift_SE start_drift_SE p0 pk changes acceptance attempts mean_q'.split())
        for label,(kind,n,a,m,h,b,sl,warm,nb,bs) in plan.items():
            ref=fermion(n,a,m,h,b) if n>10 else ed(kind,n,a,m,h,b)
            for mode in ('exact','mh'):
                if (label,mode) not in groups: continue
                ids=groups[label,mode]
                nr=len(ids)
                assert nr in (12,24) and ids==list(range(nr))
                nb=64 if nr==12 else 128
                x=np.array([np.loadtxt(folder/f'{label}_{mode}_{i:02}.csv',delimiter=',',skiprows=1)
                            for i in ids])
                assert x.shape==(nr,nb,5+(1+(mode=='exact'))*(m+1))
                obs=x[:,:,-(m+1):];raw=x[:,:,5:6+m]
                np.testing.assert_allclose(obs.sum(-1),1,atol=1e-12)
                np.testing.assert_allclose(raw.sum(-1),1,atol=1e-12)
                p=obs.mean((0,1))
                est,se=jk(obs.mean(1),a,sl)
                raw_est,raw_se=jk(raw.mean(1),a,sl)
                halves=[obs[:,i*nb//2:(i+1)*nb//2,:].mean(1) for i in range(2)]
                halfest=[jk(v,a,sl)[0] for v in halves]
                def delone(v):
                    w=(v.sum(0)-v)/(len(v)-1)
                    return -np.log(w[:,1:]/w[:,:1])/(a-1)
                dse=(delone(halves[0])-delone(halves[1])).std(0)*np.sqrt(nr-1)
                half=(halfest[0]-halfest[1])/dse
                (A,u),(B,v)=[jk(obs[i::2].mean(1),a,sl) for i in (0,1)]
                start=(A-B)/np.hypot(u,v)
                acc,tries,changes,q=x[:,:,1:5].mean((0,1))
                z=(est-ref)/se
                if mode=='exact' and kind=='h32':
                    # The first seam joins alpha separate loops. Entropy is ln(2)
                    # on every graph. Ratios of numerical roundoff are meaningless.
                    assert abs(est[0]-np.log(2.))<1e-12 and se[0]<1e-12
                    se[0]=0.
                    z[0]=half[0]=start[0]=float('nan')
                for j in range(m):
                    w.writerow([label,mode,a,b,j+1,ref[j],est[j],se[j],z[j],raw_est[j],raw_se[j],half[j],start[j],p[0],p[j+1],changes,acc,tries,q])
                print(f'{label:10} {mode:5} S{a}={est[-1]:.6f} ({se[-1]:.6f}) ref {ref[-1]:.6f} z {z[-1]:5.2f} half {half[-1]:5.2f} start {start[-1]:5.2f} p0 {p[0]:.3f} pm {p[-1]:.3f} accept {acc:.3f} lifted {tries:.3f} raw SE {raw_se[-1]:.5f}')
if __name__=='__main__':main(Path(sys.argv[1]))
