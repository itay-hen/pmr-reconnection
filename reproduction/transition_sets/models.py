"""Generate the comparison inputs and independently diagonalize the Hamiltonians."""
import csv, sys, math, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'direct/words'))
from examples import prepare
from analyze import reference
cuts=[(),(1,),(1,3),(0,2),(0,1,3),(0,1,2,3)]
cases={'mixed2':(4,2,.75,0.),'mixed3':(4,3,.75,0.),
       'mixed4':(4,4,.75,0.),'flux':(4,3,.75,.48),
       'hot':(4,3,.375,.48),'cold':(4,3,1.5,.48),
       'six':(6,3,.75,.48),'eight':(8,3,.75,.48)}
def extend(n,a,b,phi):
    d=[2,3]*(n//2)
    rows=[]
    def add(g,s,h,op):
        line=[len(s),g,*s,*h]
        for arg in itertools.product(*(range(d[i]) for i in s)):
            v=complex(op(*arg));line.extend([v.real,v.imag])
        rows.append(' '.join(map(str,line)))
    for i in range(n):
        j=(i+1)%n
        add(-1,[i,j],[0,0],lambda x,y:.35*(1-2*x/(d[i]-1))*(1-2*y/(d[j]-1)))
    add(-1,[0],[0],lambda x:.2*(1-2*x))
    add(-1,[3],[0],lambda x:-.17*(1-x))
    for i in range(0,n,2):add(i if i<4 else i+1,[i],[1],lambda x:.45)
    for step in (1,-1):
        for i in range(1,n,2):
            add(i if i<4 else i+1,[i],[step%3],lambda x:.4*np.exp(1j*step*phi))
        add(4,[0,1,2,3],[1,step%3,1,0],lambda w,x,y,z:.22*(z==0))
    # Group 4 is reserved for the controlled hop. New sites have distinct families.
    lines=[f'{n} {a} {b} {len(rows)} 6',' '.join(map(str,d)),*rows]
    for A in cuts:lines.append(' '.join(map(str,[(a-1)*math.log(math.prod(d[i] for i in A)),len(A),*A])))
    return '\n'.join(lines)+'\n'
def dense(n,a,b,phi):
    ds=[2,3]*(n//2)
    grid=np.indices(ds).reshape(n,-1)
    N=grid.shape[1];id=np.arange(N)
    Z=1-2*grid/(np.array(ds)[:,None]-1)
    K=np.diag(.35*(Z*np.roll(Z,1,axis=0)).sum(0)+.20*Z[0]-.17*Z[3]).astype(complex)
    def hop(changes,weight):
        dest=grid.copy()
        for i,h in changes.items():dest[i]=(dest[i]+h)%ds[i]
        K[np.ravel_multi_index(tuple(dest),ds),id]+=weight
    for i,d in enumerate(ds):
        if d==2:hop({i:1},.45)
        else:
            for h in [1,-1]:hop({i:h},.4*np.exp(1j*h*phi))
    for h in [1,-1]:hop({0:1,1:h,2:1},.22*(grid[3]==0))
    return K
def read_tables(text):
    rows=text.splitlines();ds=list(map(int,rows[1].split()))
    grid=np.indices(ds).reshape(len(ds),-1);N=grid.shape[1]
    mat=np.zeros((N,N),complex);groups=set()
    for line in rows[2:2+int(rows[0].split()[3])]:
        x=line.split();k=int(x[0]);s=list(map(int,x[2:k+2]));h=list(map(int,x[2+k:2+2*k]))
        groups.add(int(x[1]))
        vals=np.asarray(x[2+2*k:],float).view(complex)
        dest=grid.copy()
        for i,u in zip(s,h):dest[i]=(dest[i]+u)%ds[i]
        indices=np.ravel_multi_index(tuple(grid[s]),[ds[i] for i in s])
        mat[np.ravel_multi_index(tuple(dest),ds),np.arange(N)]+=vals[indices]
    assert groups==set(range(-1,len(ds)+1))
    return mat
def exact(c):
    n,a,b,phi=cases[c];ds=[2,3]*(n//2)
    text=extend(n,a,b,phi)
    if c.startswith('mixed') or c=='flux':
        assert text==prepare(c)
    path=Path('inputs')/(c+'.txt')
    if path.exists():assert path.read_text()==text
    else:path.write_text(text)
    K=dense(n,a,b,phi)
    np.testing.assert_allclose(K,K.conj().T,rtol=0,atol=1e-12)
    np.testing.assert_allclose(K,read_tables(text),rtol=0,atol=1e-12)
    lam,U=np.linalg.eigh(K)
    p=np.exp(b*(lam-lam.max()));p/=p.sum()
    rho=(U*p)@U.conj().T
    z=[]
    for cut in cuts:
        l=math.prod(ds[i] for i in cut);r=len(p)//l
        axes=list(cut)+[i for i in range(n) if i not in cut]
        t=rho.reshape(ds*2).transpose(axes+[i+n for i in axes]).reshape(l,r,l,r)
        eig=np.linalg.eigvalsh(np.trace(t,axis1=1,axis2=3))
        assert min(eig)>0 and abs(sum(eig)-1)<1.e-10
        z.append(np.log((eig**a).sum())/(1-a))
    if c.startswith('mixed') or c=='flux':np.testing.assert_allclose(z,reference(c),atol=1.e-12,rtol=0)
    return z
if __name__=='__main__':
    Path('inputs').mkdir(exist_ok=True)
    for name in ('qubit','ring'):
        f=Path('inputs')/(name+'.txt')
        if f.exists():assert f.read_text()==prepare(name)
        else:f.write_text(prepare(name))
    with open('exact.csv','w') as out:
        w=csv.writer(out);w.writerow(['case','N','alpha','beta','phi',*['S'+str(i) for i in range(6)]])
        for c,x in cases.items():
            s=exact(c);print(c,s[2],flush=True);w.writerow([c,*x,*s])
