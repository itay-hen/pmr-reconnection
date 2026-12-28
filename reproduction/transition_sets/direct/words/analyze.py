"""Diagonalization in the original basis and independent-run jackknife."""
from pathlib import Path
from functools import reduce
import numpy as np
import csv,sys
from examples import cases,settings,prepare

def dense(case):
    kind,a,b,phi=cases[case]
    dims,cuts=settings(case)
    def op(factors):
        return reduce(np.kron,[factors.get(i,np.eye(d)) for i,d in enumerate(dims)])
    X=np.array([[0.,1.],[1.,0.]])
    Z=[np.diag(np.linspace(1,-1,d)) for d in dims]
    if kind=='qubit':return .7*X
    n=len(dims)
    K=sum(op({i:Z[i],(i+1)%n:Z[(i+1)%n]}) for i in range(n))
    if kind=='ring':return K+.6*sum(op({i:X}) for i in range(n))
    T=np.roll(np.eye(3),1,axis=0)
    F=T*np.exp(1j*phi)+T.T*np.exp(-1j*phi)
    return (.35*K+.20*op({0:Z[0]})-.17*op({3:Z[3]})
            +.45*(op({0:X})+op({2:X}))+.40*(op({1:F})+op({3:F}))
            +.22*op({0:X,1:T+T.T,2:X,3:np.diag([1.,0.,0.])}))

def reference(case):
    _,a,b,_=cases[case]
    dims,cuts=settings(case)
    K=dense(case);np.testing.assert_allclose(K,K.T.conj())
    E,U=np.linalg.eigh(K);w=np.exp(b*(E-E.max()))
    rho=(U*(w/w.sum()))@U.T.conj()
    ans=[]
    for cut in cuts:
        d=int(np.prod([dims[i] for i in cut]))
        order=list(cut)+[i for i in range(len(dims)) if i not in cut]
        x=rho.reshape(dims*2).transpose(order+[i+len(dims) for i in order])
        r=np.einsum('abcb->ac',x.reshape(d,-1,d,len(K)//d))
        ans.append(np.trace(np.linalg.matrix_power(r,a)).real)
    return np.log(ans)/(1-a)

def analyze(folder):
    with open(folder/'summary.csv','w',newline='') as f:
        out=csv.writer(f)
        out.writerow('case alpha k subset S SE reference z half_z p phase im imSE acceptance mean_q'.split())
        for name,(_,a,b,phi) in cases.items():
            dim,cuts=settings(name)
            assert (folder/(name+'.txt')).read_text()==prepare(name)
            refs=reference(name)
            bias=(a-1)*np.log([np.prod([dim[i] for i in cut]) for cut in cuts])
            x=np.stack([np.loadtxt(folder/f'{name}_{i:02}.csv',delimiter=',',skiprows=1) for i in range(24)])
            assert x.shape==(24,128,3+3*len(cuts))
            prob=x[:,:,3::3];re=x[:,:,4::3];im=x[:,:,5::3]
            np.testing.assert_allclose(prob.sum(2),1,atol=1e-12)
            if phi==0.:np.testing.assert_array_equal(prob,re)
            def entropy(z):
                if np.min(z)<=0:raise ValueError('unresolved sign or missing support')
                return (bias-np.log(z/z[...,0:1]))/(a-1)
            def loo(z):
                y=z.mean(1)
                return entropy((y.sum(0)-y)/(len(y)-1))
            def error(z):return z.std(0)*np.sqrt(len(z)-1)
            est=entropy(re.mean((0,1)))
            se=error(loo(re))
            u,v=np.split(re,2,axis=1)
            dh=entropy(u.mean((0,1)))-entropy(v.mean((0,1)))
            sh=error(loo(u)-loo(v))
            for k,cut in enumerate(cuts):
                p=prob[:,:,k].mean()
                ph=re[:,:,k].mean()/p
                ih=im[:,:,k].mean();ise=im[:,:,k].mean(1).std(ddof=1)/np.sqrt(len(im))
                z=(est[k]-refs[k])/se[k] if k else 0
                hz=dh[k]/sh[k] if k else 0
                out.writerow([name,a,k,'+'.join(map(str,cut)),est[k],se[k],refs[k],z,hz,p,ph,ih,ise,x[:,:,1].mean(),x[:,:,2].mean()])
                print(f'{name:8} {k} {est[k]:.6f} ± {se[k]:.6f} ref {refs[k]:.6f} z {z:5.2f} half {hz:5.2f} phase {ph:.3f}')
if __name__=='__main__':analyze(Path(sys.argv[1]))
