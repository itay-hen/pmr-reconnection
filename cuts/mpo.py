"""Independent reference: matrix product density operator, fourth-order Trotter evolution in inverse temperature."""
import os
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
import numpy as np,sys,json
from scipy.linalg import expm,svd
from math import prod
def S(d):
    s=(d-1)/2;m=np.arange(d)-s;p=np.zeros((d,d))
    for k in range(d-1):p[k+1,k]=np.sqrt(s*(s+1)-m[k]*(m[k]+1))
    return np.diag(m),p
def evolve(N,beta,steps,chi,eps=1e-13,snap=None):
    dim=[2,3]*(N//2)
    hs=[]
    for i in range(N-1):
        za,pa=S(dim[i]);zb,pb=S(dim[i+1]);hs.append(np.kron(za,zb)+.5*(np.kron(pa,pb.T)+np.kron(pa.T,pb)))
    # tensors l,ket,bra,r with orthogonality center tracked by sweeping
    A=[np.eye(d).reshape(1,d,d,1)/np.sqrt(d) for d in dim];logn=[.5*sum(np.log(dim))]
    def layer(tau,parity,right):
        # sweep all bonds; identity on the other parity, to keep the canonical form
        order=range(N-1) if right else range(N-2,-1,-1)
        for i in order:
            a,b=A[i],A[i+1];da,db=dim[i],dim[i+1]
            t=np.einsum('lkbm,mKBr->lkKbBr',a,b)
            if i%2==parity:
                g=gate(i,tau)
                l,r=t.shape[0],t.shape[-1]
                t=np.einsum('xy,lyzr->lxzr',g,t.reshape(l,da*db,da*db,r));t=np.einsum('lxzr,zw->lxwr',t,g.T).reshape(l,da,db,da,db,r)
            l,r=t.shape[0],t.shape[-1]
            M=t.transpose(0,1,3,2,4,5).reshape(l*da*da,db*db*r)
            try:u,s,v=np.linalg.svd(M,full_matrices=False)
            except np.linalg.LinAlgError:u,s,v=svd(M,full_matrices=False,lapack_driver='gesvd')
            c=min(chi,int((s>eps*s[0]).sum()));s=s[:c];n=np.linalg.norm(s);logn[0]+=np.log(n);s=s/n
            if right:A[i]=u[:,:c].reshape(l,da,da,c);A[i+1]=(s[:,None]*v[:c]).reshape(c,db,db,r)
            else:A[i]=(u[:,:c]*s).reshape(l,da,da,c);A[i+1]=v[:c].reshape(c,db,db,r)
    cache={}
    def gate(i,tau):
        k=(i,round(tau,14))
        if k not in cache:cache[k]=expm(-tau/2*hs[i])
        return cache[k]
    dt=beta/steps;p=1/(4-4**(1/3));right=True
    for _ in range(steps):
        for c in (p,p,1-4*p,p,p):
            for t,par in ((c*dt/2,0),(c*dt,1),(c*dt/2,0)):
                layer(t,par,right);right=not right
        if snap is not None:snap((_+1)*dt,dim,[x.copy() for x in A],logn[0])
    return dim,A
def moments(dim,A,alpha):
    """ln Tr rho_A^alpha for all prefixes and suffixes"""
    N=len(A);tr=[np.einsum('lkkr->lr',a) for a in A]
    R=[None]*(N+1);R[N]=np.ones(1)
    for i in range(N-1,-1,-1):R[i]=tr[i]@R[i+1]
    L=[None]*(N+1);L[0]=np.ones(1)
    for i in range(N):L[i+1]=L[i]@tr[i]
    lz=np.log(R[0][0]);
    def run(As,env):
        v=np.ones((1,)*alpha);out=[];lg=0.
        for a,e in zip(As,env):
            # sum over cyclic physical indices of alpha copies
            if alpha==2:
                x=np.einsum('ab,axyc->bxyc',v,a);w=np.einsum('bxyc,byxd->cd',x,a)
            else:
                x=np.einsum('abf,axyc->bfxyc',v,a);x=np.einsum('bfxyc,byzd->fxzcd',x,a);w=np.einsum('fxzcd,fzxe->cde',x,a)
            m=abs(w).max();lg+=np.log(m);v=w/m
            q=v
            for _ in range(alpha):q=np.tensordot(q,e,(0,0))
            out.append(float(np.log(q)+lg-alpha*lz))
        return out
    pre=run(A,[R[i+1] for i in range(N)])
    rev=[a.transpose(3,1,2,0) for a in A[::-1]]
    suf=run(rev,[L[N-1-i] for i in range(N)])
    return pre,suf   # prefix sizes 1..N, suffix sizes 1..N
if __name__=='__main__':
    N,beta,steps,chi=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
    dim,A=evolve(N,beta,steps,chi);o={'N':N,'beta':beta,'steps':steps,'chi':chi,'bond':max(a.shape[0] for a in A)}
    for al in (2,3):
        if al==3 and chi>44:continue
        p,s=moments(dim,A,al);o[f'pre{al}']=[x/(1-al) for x in p];o[f'suf{al}']=[x/(1-al) for x in s]
    json.dump(o,open(f'build/ref_{N}_{beta}_{steps}_{chi}.json','w'));print(N,beta,steps,chi,'bond',o['bond'])
