import numpy as np,itertools,math
from math import factorial as F,comb
b=.7;al=2;dim=[2,3];rng=np.random.default_rng(3)
D0=rng.uniform(-.6,.6,(2,3));X=np.array([rng.uniform(.3,.9)*np.exp(1j*.7),0,0]) # flip site 0 only if site 1 is 0
Xa=np.array([X,X.conj()]);T=rng.uniform(.3,.9,(2,3))*np.exp(1j*rng.uniform(0,2,(2,3)))
terms=[(lambda z:Xa[z[0],z[1]],(1,0),0,abs(Xa).max()),(lambda z:T[z],(0,1),1,abs(T).max()),(lambda z:T[z[0],(z[1]-1)%3].conj(),(0,2),1,abs(T).max())]
cuts=[(),(0,),(1,),(0,1)];eta=[1.,1.7,2.2,4.1]
def dd(x):
    # divided difference of exp(b x) through the bidiagonal matrix exponential
    from scipy.linalg import expm
    n=len(x);return expm(b*(np.diag(x)+np.diag(np.ones(n-1),1)))[0,-1] if n>1 else math.exp(b*x[0])
def recon(u,w,A):
    d=[[0,0],[0,0]]
    for r,t in w:
        for i in(0,1):d[r][i]=(d[r][i]+terms[t][1][i])%dim[i]
    z=[list(u[0]),list(u[1])]
    for i in(0,1):
        if i in A:
            if (d[0][i]+d[1][i])%dim[i]:return None
            z[1][i]=(z[0][i]+d[0][i])%dim[i]
        elif d[0][i] or d[1][i]:return None
    return tuple(map(tuple,z))
def L(z,w):
    z=[tuple(q) for q in z];e=[sum(D0[q] for q in z)];p=1
    for r,t in w:
        p*=abs(terms[t][0](z[r]))
        if p==0:return 0.
        z[r]=tuple((z[r][i]+terms[t][1][i])%dim[i] for i in(0,1));e.append(sum(D0[q] for q in z))
    return p*dd(e)
letters=[(r,t) for r in(0,1) for t in range(3)];words=[w for q in range(4) for w in itertools.product(letters,repeat=q)]
sites=list(itertools.product(range(2),range(3)));roots=list(itertools.product(sites,sites))
st=[];Fa=[];phys=[]
for w in words:
    for u in roots:
        f=[];ph=[]
        for k,A in enumerate(cuts):
            z=recon(u,w,A);v=eta[k]*np.prod([dim[i]**(1-al) for i in A])*L(z,w) if z else 0.;f.append(v);ph.append((k,z,w) if v>0 else None)
        if sum(f)>0:st.append((u,w));Fa.append(f);phys.append(ph)
Fa=np.array(Fa);U=Fa.sum(1);n=len(st);print('word states',n)
rate=lambda w:math.prod(b*terms[t][3] for _,t in w)
Lam=[al*b*terms[0][3],al*b*(terms[1][3]+terms[2][3])]
Q=np.array([rate(w)/F(len(w)) for _,w in st])*math.exp(-sum(Lam))
idx={s:i for i,s in enumerate(st)};q=np.zeros((n,n))
wi=[w for _,w in st];ui=[u for u,_ in st]
split=[[([l for l in w if terms[l[1]][2]!=g],[l for l in w if terms[l[1]][2]==g]) for w in wi] for g in(0,1)]
bywords={};[bywords.setdefault(tuple(u),[]).append(i) for i,u in enumerate(ui)]
q+=.05*Q[None,:]/36
for i in range(n):
    u,w=st[i]
    for s in(0,1):
        for a in itertools.product(range(dim[s]),repeat=2):
            v=tuple(tuple(a[r] if j==s else u[r][j] for j in(0,1)) for r in(0,1));k=idx.get((v,w))
            if k is not None:q[i,k]+=.35/2/dim[s]**2
    for g in(0,1):
        for j in bywords[u]:
            if split[g][j][0]==split[g][i][0]:
                add=split[g][j][1];q[i,j]+=.5/2*math.exp(-Lam[g])*rate(add)/F(len(add))/comb(len(wi[j]),len(add))
    N=len(w)
    for a in range(N):
        for c in range(N):
            v=list(w);v[a],v[c]=v[c],v[a];k=idx.get((u,tuple(v)))
            if k is not None:q[i,k]+=.1/N/N
R=U/ (Q/1)
M=q*np.minimum(1,(R[None,:]/R[:,None]))
print('word flux asymmetry',abs(U[:,None]*M-(U[:,None]*M).T).max()/ (U[:,None]*M).max())
np.fill_diagonal(M,0);M[np.arange(n),np.arange(n)]=1-M.sum(1) # longer words rejected: truncated chain
P=sorted({p for ph in phys for p in ph if p});pi=np.zeros(len(P));ix={p:i for i,p in enumerate(P)}
G=np.zeros((n,len(P)));   # P(A,z,w | u,w)
Rr=np.zeros((len(P),n))   # P(u | A,z,w)
for i in range(n):
    for k in range(4):
        if phys[i][k]:
            j=ix[phys[i][k]];G[i,j]=Fa[i,k]/U[i];Rr[j,i]=1/np.prod([dim[s]**(al-1) for s in cuts[k]])
for j,(k,z,w) in enumerate(P):pi[j]=eta[k]*L(z,w)
K=Rr@M@G;fl=pi[:,None]*K
print('physical states',len(P),'rows sum to 1 within',abs(K.sum(1)-1).max(),'root law normalized',abs(Rr.sum(1)-1).max())
print('physical flux asymmetry',abs(fl-fl.T).max()/fl.max(),' stationarity |pi K-pi|/max pi',abs(pi@K-pi).max()/pi.max(),'nonzero fluxes',(fl>0).sum())
