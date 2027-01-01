"""Exact entropies of the open 4x4 Heisenberg lattice by magnetization sectors: square_exact.py M [M ...], then square_exact.py merge
H is taken in the original basis, as the sublattice rotation leaves the moments unchanged. Sector N-M follows from sector M by flipping all spins."""
import os
os.environ['VECLIB_MAXIMUM_THREADS']='4'
import sys,json,numpy as np,models as M
N=16;d,t=M.heisenberg(4,4);bonds=[s for g,s,h,f in t if g>=0]
ladder=lambda b,K:[b*(j/K)**2 for j in range(1,K+1)]
betas=ladder(.5,17)+ladder(.5,21)+ladder(1.,24)
subs=[(0,1,4,5),(0,1,2,3),tuple(range(8))];shift=-60.
count=np.array([bin(i).count('1') for i in range(1<<N)]);bit=lambda s,i:(s>>i)&1
if sys.argv[1]!='merge':
    for m in map(int,sys.argv[1:]):
        S=np.flatnonzero(count==m);n=len(S);pos=-np.ones(1<<N,int);pos[S]=np.arange(n);H=np.zeros((n,n))
        for i,j in bonds:
            a,b=bit(S,i),bit(S,j);H[np.arange(n),np.arange(n)]+=1-2*(a^b);k=np.flatnonzero(a!=b);H[pos[S[k]^(1<<i)^(1<<j)],k]+=2
        e,u=np.linalg.eigh(H);print('diagonalized',m,n,flush=True);out={}
        W=[np.exp(-b*(e-shift)) for b in betas]
        for s,A in enumerate(subs):
            B=[i for i in range(N) if i not in A];R=np.zeros((len(betas),1<<len(A),1<<len(A)))
            a=sum(bit(S,i)<<k for k,i in enumerate(A));c=sum(bit(S,i)<<k for k,i in enumerate(B))
            for v in np.unique(c):
                k=np.flatnonzero(c==v);x=u[k]
                for r,w in enumerate(W):R[r][np.ix_(a[k],a[k])]+=(x*w)@x.T
            out[f'r{s}']=R
        np.savez(f'data/sector{m}.npz',z=[w.sum() for w in W],**out);print('done',m,flush=True)
else:
    Z=0;R=[0]*3
    for m in range(N//2+1):
        f=np.load(f'data/sector{m}.npz');Z=Z+f['z']*(1 if 2*m==N else 2)
        for s in range(3):x=f[f'r{s}'];R[s]=R[s]+(x if 2*m==N else x+x[:,::-1,::-1])
    out=[{'beta':b,'lnZ':float(np.log(Z[i])-b*shift),**{str(al):[float(np.log((np.linalg.eigvalsh(R[s][i]/Z[i]).clip(0)**al).sum())/(1-al)) for s in range(3)] for al in(2,3)}} for i,b in enumerate(betas)]
    print('traces',[float(np.trace(R[s][-1])/Z[-1]) for s in range(3)]);json.dump({'subsystems':subs,'rows':out},open('data/square_exact.json','w'));print(out[-1])
