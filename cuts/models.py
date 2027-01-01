"""Inputs of the cuts program (tables of -H at the departure state) and exact references."""
import itertools,math,functools
import numpy as np
def text(dims,alpha,beta,terms,cuts):
    """terms: (family or -1, sites, shifts, function of the departure labels giving the element of -H)"""
    rows=[]
    for g,s,h,f in terms:
        v=[complex(f(*a)) for a in itertools.product(*(range(dims[i]) for i in s))]
        rows.append(' '.join(map(str,[len(s),g,*s,*h]))+' '+' '.join(f'{x.real!r} {x.imag!r}' for x in v))
    return '\n'.join([f'{len(dims)} {alpha} {beta!r} {len(rows)} {len(cuts)}',' '.join(map(str,dims)),*rows,*(' '.join(map(str,[0,len(A),*A])) for A in cuts)])+'\n'
def mixed(n,phi):
    d=[2,3]*(n//2);z=lambda i,x:1-2*x/(d[i]-1);t=[]
    for i in range(n):
        j=(i+1)%n;t.append((-1,[i,j],[0,0],lambda x,y,i=i,j=j:.35*z(i,x)*z(j,y)))
    t+=[(-1,[0],[0],lambda x:.2*z(0,x)),(-1,[3],[0],lambda x:-.17*z(3,x))]
    for i in range(n):
        if d[i]==2:t.append((i,[i],[1],lambda x:.45))
        else:t+=[(i,[i],[s%3],lambda x,s=s:.4*np.exp(1j*s*phi)) for s in(1,-1)]
    t+=[(n,[0,1,2,3],[1,s%3,1,0],lambda a,b,c,e:.22*(e==0)) for s in(1,-1)]
    return d,t
def ising(n,h):
    return [2]*n,[(-1,[i,i+1],[0,0],lambda x,y:(1-2*x)*(1-2*y)) for i in range(n-1)]+[(i,[i],[1],lambda x:h) for i in range(n)]
def heisenberg(lx,ly):
    """open lattice, Pauli units, one sublattice rotated, sites numbered along the rows"""
    b=[(y*lx+x,y*lx+x+1) for y in range(ly) for x in range(lx-1)]+[(y*lx+x,y*lx+x+lx) for y in range(ly-1) for x in range(lx)]
    b.sort();t=[(-1,[i,j],[0,0],lambda x,y:(1-2*x)*(1-2*y)) for i,j in b]
    return [2]*(lx*ly),t+[(k,[i,j],[1,1],lambda x,y:2.*(x==y)) for k,(i,j) in enumerate(b)]
def spin(d):
    s=(d-1)/2;m=s-np.arange(d);return m,np.diag(np.sqrt(s*(s+1)-m[1:]*(m[1:]+1)),1)
def alternating(n):
    d=[2,3]*(n//2);t=[]
    for i in range(n-1):
        (ma,pa),(mb,pb)=spin(d[i]),spin(d[i+1]);a,b=d[i],d[i+1]
        t.append((-1,[i,i+1],[0,0],lambda x,y,ma=ma,mb=mb:-ma[x]*mb[y]))
        for A,B,u,v in((pa.T,pb,1,b-1),(pa,pb.T,a-1,1)):
            t.append((i,[i,i+1],[u,v],lambda x,y,A=A,B=B,u=u,v=v,a=a,b=b:.5*A[(x+u)%a,x]*B[(y+v)%b,y]))
    return d,t
def dense(d,terms):
    """matrix of -H"""
    grid=np.indices(d).reshape(len(d),-1);n=grid.shape[1];K=np.zeros((n,n),complex)
    for g,s,h,f in terms:
        to=grid.copy()
        for i,u in zip(s,h):to[i]=(to[i]+u)%d[i]
        K[np.ravel_multi_index(tuple(to),d),np.arange(n)]+=np.array([f(*grid[s,k]) for k in range(n)])
    assert np.allclose(K,K.conj().T);return K if abs(K.imag).max()>0 else K.real
def exact(d,terms,cuts,alpha,betas):
    """ln G_A for every beta (rows) and subsystem (columns)"""
    e,u=np.linalg.eigh(dense(d,terms));out=[]
    for b in betas:
        s=(b*e).max();r=((u*np.exp(b*e-s))@u.conj().T).reshape(d*2);line=[]
        for A in cuts:
            B=[i for i in range(len(d)) if i not in A];a=math.prod(d[i] for i in A);n=len(d);p=[*A,*B]
            x=r.transpose(p+[i+n for i in p]).reshape(a,-1,a,math.prod(d)//a)
            line.append(alpha*s+np.log((np.linalg.eigvalsh(np.einsum('iaja->ij',x)).clip(0)**alpha).sum()) if A else alpha*np.log(np.exp(b*e).sum()))
        out.append(line)
    return np.array(out)
def free_ising(n,h,beta,alpha):
    """S_alpha of the first k=1..n sites of the open chain, from the Majorana covariance matrix"""
    M=np.zeros((2*n,2*n))
    for i in range(n):M[2*i,2*i+1]=2*h
    for i in range(n-1):M[2*i+1,2*i+2]=2
    M-=M.T;e,u=np.linalg.eigh(1j*M);G=(u*np.tanh(beta*e/2))@u.conj().T;S=[]
    for k in range(1,n+1):
        v=np.sort(np.linalg.eigvalsh(G[:2*k,:2*k]))[k:].clip(0,1)
        S.append(np.log(((1+v)/2)**alpha+((1-v)/2)**alpha).sum()/(1-alpha))
    return np.array(S)
