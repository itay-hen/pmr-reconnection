"""Open chain of alternating spin 1/2 and spin 1, H=J sum s_i.S_{i+1}, J=1, after a sublattice rotation making hops of -H positive."""
import sys,numpy as np
from itertools import product
from math import log,prod
def write(name,N,beta,alpha,cuts,rate):
    dim=[2,3]*(N//2);sp=[(d-1)/2 for d in dim];L=[]
    def add(g,s,sh,f):
        e=[f(*v) for v in product(*(range(dim[i]) for i in s))]
        L.append(' '.join(map(str,[len(s),g,*s,*sh]+[x for z in e for x in (float(z),0.)])))
    up=lambda S,m:np.sqrt(max(0,S*(S+1)-m*(m+1)))
    for i in range(N-1):
        a,b=sp[i],sp[i+1]
        add(-1,[i,i+1],[0,0],lambda x,y:-(x-a)*(y-b))
        # S+S- and S-S+ of the bond
        add(i,[i,i+1],[1%dim[i],-1%dim[i+1]],lambda x,y:.5*up(a,x-a)*up(b,-(y-b)))
        add(i,[i,i+1],[-1%dim[i],1%dim[i+1]],lambda x,y:.5*up(a,-(x-a))*up(b,y-b))
    H=[f'{N} {alpha} {beta} {len(L)} {len(cuts)}',' '.join(map(str,dim))]
    for c in cuts:L.append(' '.join(map(str,[rate*sum(log(dim[i]) for i in c),len(c),*c])))
    open(name,'w').write('\n'.join(H+L)+'\n')
def ed(N,beta,alpha,ks):
    dim=[2,3]*(N//2);D=prod(dim);H=np.zeros((D,D))
    def S(d):
        s=(d-1)/2;m=np.arange(d)-s;p=np.zeros((d,d))
        for k in range(d-1):p[k+1,k]=np.sqrt(s*(s+1)-m[k]*(m[k]+1))
        return np.diag(m),p
    for i in range(N-1):
        za,pa=S(dim[i]);zb,pb=S(dim[i+1])
        h=np.kron(za,zb)+.5*(np.kron(pa,pb.T)+np.kron(pa.T,pb))
        H+=np.kron(np.kron(np.eye(prod(dim[:i])),h),np.eye(prod(dim[i+2:])))
    w,v=np.linalg.eigh(H);p=np.exp(-beta*(w-w[0]));r=(v*(p/p.sum()))@v.T;o=[]
    for k in ks:
        a=prod(dim[:k]);R=np.einsum('ajbj->ab',r.reshape(a,D//a,a,D//a));e=np.linalg.eigvalsh(R)
        o.append(np.log((e.clip(0)**alpha).sum())/(1-alpha))
    return o
