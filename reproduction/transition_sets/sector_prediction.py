"""Third Renyi entropies of the eight-site system restricted to vanishing
displacement of the controlled hop, compared with the runs which never left it.
Usage: python3 sector_prediction.py [OUTPUT.csv]
Reads exact.csv, sectors.csv and repeat8_runs.csv next to this script.
"""
from functools import reduce
from pathlib import Path
import csv,sys
import numpy as np

data=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else data/'sector_prediction.csv'
dims=[2,3]*4
beta,phi=.75,.48
subsystems=[(),(1,),(1,3),(0,2),(0,1,3),(0,1,2,3)]
eta=np.array([np.prod([dims[i] for i in A],initial=1.)**2 for A in subsystems])
X=np.array([[0,1],[1,0]]); T=np.roll(np.eye(3),1,axis=0)
Z=[np.diag([1.,-1.]),np.diag([1.,0.,-1.])]

def op(factors):
    return reduce(np.kron,[factors.get(i,np.eye(dims[i])) for i in range(8)])

H0=sum(-.35*op({i:Z[i%2],(i+1)%8:Z[(i+1)%2]}) for i in range(8))-.2*op({0:Z[0]})+.17*op({3:Z[1]})+0j
for i in range(8):
    H0+=-.45*op({i:X}) if i%2==0 else -.4*(np.exp(1j*phi)*op({i:T})+np.exp(-1j*phi)*op({i:T.T}))
hop=-.22*op({0:X,1:T,2:X,3:np.diag([1.,0.,0.])})

def traces(theta):
    """Unnormalized replicated partition functions with the twisted hop."""
    e,u=np.linalg.eigh(H0+np.exp(1j*theta)*hop+np.exp(-1j*theta)*hop.T)
    r=((u*np.exp(-beta*e))@u.conj().T).reshape(dims*2)
    result=[]
    for A in subsystems:
        row='abcdefgh'; col=''.join(c.upper() if i in A else c for i,c in enumerate(row))
        kept=''.join(row[i] for i in A); size=int(np.prod([dims[i] for i in A]))
        m=np.einsum(row+col+'->'+kept+kept.upper(),r,optimize=True).reshape(size,size)
        result.append(np.trace(m@m@m).real)
    return np.array(result)

def entropy(g): return -.5*np.log(g[...,1:]/g[...,:1])
def read(name):
    with (data/(name+'.csv')).open() as f: return list(csv.DictReader(f))

g=np.array([traces(2*np.pi*j/6) for j in range(6)])
full,sector=entropy(g[0]),entropy(g.mean(0))
exact=next(r for r in read('exact') if r['case']=='eight')
assert np.allclose(full,[float(exact[f'S{i}']) for i in range(1,6)],rtol=0,atol=1e-10)
seeds={r['seed'] for r in read('sectors') if r['method']=='word' and float(r['occupation'])==0}
runs=[r for r in read('repeat8_runs') if r['method']=='word' and r['seed'] in seeds and int(r['retained'])]
assert len(runs)==len(seeds)==62
y=np.array([[float(r[f're{i}']) for i in range(6)] for r in runs])
S=entropy(y/eta)
mean,error=S.mean(0)-full,S.std(0,ddof=1)/np.sqrt(len(S))
print('residuals in units of the error',(mean-(sector-full))/error)
with out.open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['subsystem','S3_exact','S3_zero_displacement','predicted_shift','observed_shift','error'])
    for A,*v in zip(subsystems[1:],full,sector,sector-full,mean,error):
        w.writerow([' '.join(map(str,A))]+[f'{x:.8f}' for x in v])
print(out.read_text())
