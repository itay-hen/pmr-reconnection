"""Sums the weights of all sequences through order Q with all positions of the cuts, for a qubit and a three-level site."""
import itertools,math,numpy as np
d=[2,3];beta=.17;Q=7;rng=np.random.default_rng(54)
E=rng.normal(size=(2,3))*.5;P=[(1,0),(0,1),(0,2),(1,1),(1,2)]
amp={}
for p in P:
    q=tuple(-x%n for x,n in zip(p,d))
    if q in amp and q!=p:amp[p]={((a+p[0])%2,(b+p[1])%3):None for a in range(2) for b in range(3)}
    amp[p]={(a,b):0.1*(rng.normal()+1j*rng.normal()) for a in range(2) for b in range(3)}   # indexed by the state reached
for p in P:                                                                                  # make H Hermitian
    q=tuple(-x%n for x,n in zip(p,d))
    for (a,b) in list(amp[p]):
        s=((a+q[0])%2,(b+q[1])%3);amp[q][s]=np.conj(amp[p][(a,b)])
amp[(1,1)][(0,1)]=0;amp[(1,2)][(1,0)]=0                                                      # a forbidden transition
idx=lambda a,b:3*a+b
H=np.diag(E.reshape(-1)).astype(complex)
for p in P:
    for a in range(2):
        for b in range(3):t=((a+p[0])%2,(b+p[1])%3);H[idx(*t),idx(a,b)]+=amp[p][t]
assert np.allclose(H,H.conj().T)
def dd(e):
    a=max(e);t=[beta*(a-x) for x in e];q=len(e)-1;v=[1.]+[0.]*30
    for u in t:
        for j in range(1,31):v[j]+=u*v[j-1]/(q+j)
    return (-beta)**q/math.factorial(q)*math.exp(-beta*a)*sum(v)
from functools import lru_cache
@lru_cache(None)
def element(z,seq):
    w=1.;e=[E[z]]
    for p in seq:
        z=((z[0]+p[0])%2,(z[1]+p[1])%3);w=w*amp[p][z];e.append(E[z])
    return z,w*dd(e)
states=list(itertools.product(range(2),range(3)))
def total(A,alpha):
    """sum over labels, sequences of length q<=Q and cuts 0<=c_1<=...<=q"""
    # transfer form: segments of every length, closed on B, then all positions of the cuts
    T=[{} for _ in range(Q+1)]
    for q in range(Q+1):
        for seq in itertools.product(P,repeat=q):
            for z in states:
                y,w=element(z,seq)
                if all(y[i]==z[i] for i in range(2) if i not in A):
                    a,b=tuple(z[i] for i in A),tuple(y[i] for i in A);T[q][(a,b)]=T[q].get((a,b),0)+w
    lab=sorted({k[0] for t in T for k in t});mat=[np.array([[t.get((a,b),0) for b in lab] for a in lab]) for t in T]
    return sum(np.trace(np.linalg.multi_dot([mat[l] for l in ls]) if alpha>1 else mat[ls[0]]) for ls in itertools.product(range(Q+1),repeat=alpha) if sum(ls)<=Q)
e,u=np.linalg.eigh(H);r=((u*np.exp(-beta*e))@u.conj().T).reshape(2,3,2,3)
for alpha in(2,3):
    for A in((),(0,),(1,),(0,1)):
        m=np.array([[np.trace(r.reshape(6,6))]]) if not A else np.einsum('abcb->ac',r) if A==(0,) else np.einsum('abac->bc',r) if A==(1,) else r.reshape(6,6)
        x=np.trace(np.linalg.matrix_power(m,alpha)).real;s=total(A,alpha);print(alpha,A,x,abs(s-x));assert abs(s-x)<1e-9*abs(x)
b=sum(max(abs(v) for v in amp[p].values()) for p in P);print('hop bound',b,'energy',abs(E).max())
