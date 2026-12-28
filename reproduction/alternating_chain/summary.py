"""Collect all series. N=8 references are exact, others tensor network. Later series replace the first for the figure."""
import csv,glob,os,sys,numpy as np
from math import prod
sys.path.insert(0,'prod')
from ana import result
import ana
def exact(N,beta,a):
    dim=[2,3]*(N//2);D=prod(dim);H=np.zeros((D,D))
    from mpo import S
    for i in range(N-1):
        za,pa=S(dim[i]);zb,pb=S(dim[i+1]);h=np.kron(za,zb)+.5*(np.kron(pa,pb.T)+np.kron(pa.T,pb))
        H+=np.kron(np.kron(np.eye(prod(dim[:i])),h),np.eye(prod(dim[i+2:])))
    w,v=np.linalg.eigh(H);p=np.exp(-beta*(w-w[0]));r=(v*(p/p.sum()))@v.T
    f=lambda R:np.log((np.linalg.eigvalsh(R).clip(0)**a).sum())/(1-a)
    pre=[];suf=[]
    for k in range(1,N+1):
        m=prod(dim[:k]);pre.append(f(np.einsum('ajbj->ab',r.reshape(m,D//m,m,D//m))))
        m=prod(dim[:N-k]);suf.append(f(np.einsum('jajb->ab',r.reshape(m,D//m,m,D//m))))
    return np.array(pre+suf+[pre[k-1]+suf[N-k-1]-pre[-1] for k in range(1,N)])
def table(folders,out):
    w=csv.writer(open(out,'w'));w.writerow('kind N beta alpha k value error reference'.split())
    S={}
    for d in folders:
        for t in sorted(glob.glob(d+'/mix_*.json')):S[os.path.basename(t)]=t
    for t in S.values():
        os.chdir(os.path.dirname(t));m,f,se,X=result(os.path.basename(t)[:-5]);N=m['N']
        r=exact(N,m['beta'],m['alpha']) if N==8 else ana.reference(N,m['beta'],m['alpha'],len(f));os.chdir('..')
        for i in range(len(f)):
            kind,k=('S',i+1) if i<N else ('Sright',i+1-N) if i<2*N else ('I',i+1-2*N)
            w.writerow([kind,N,m['beta'],m['alpha'],k,repr(float(f[i])),repr(float(se[i])),repr(float(r[i]))])
        z=(f-r)/se;print(t,len(X),'runs rms z %.2f max %.2f'%(np.sqrt((z**2).mean()),abs(z).max()),'site %.4f(%.4f)'%(f[0],se[0]),'n',len(f))
table(['ed','prod'],'first.csv');table(['ed','prod','rep'],'final.csv')
