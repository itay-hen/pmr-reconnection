"""Check root multiplicity and displacement constraints against direct traces."""
import io, tempfile,subprocess,sys
from pathlib import Path
from examples import prepare
from analyze import dense
import numpy as np

def run(exe,model,order):
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'model.txt';f.write_text(model)
        rows=np.loadtxt(io.StringIO(subprocess.check_output([exe,str(f),str(order)],text=True)))
    return rows[:,0]+1j*rows[:,1]

# Nontrivial biases, repeated nodes, mixed 2-by-3 sites, a controlled zero,
# nonuniform complex amplitudes and a disconnected pair of singleton masks.
def check(exe):
    model="""2 2 0.17 3 4
2 3
2 -1 0 1 0 0 0.8 0 -0.4 0 -0.4 0 -0.3 0 0.4 0 0.3 0
2 0 0 1 0 1 0.15 0.05 0.1 0.12 0.2 0 0 0 0.1 0.1 0.15 0.05
2 0 0 1 0 2 0.2 0 0.15 -0.05 0.1 -0.12 0.15 -0.05 0 0 0.1 -0.1
0.35 0
-0.3 1 1
0.9 1 0
1.5 2 0 1
"""
    K=np.diag([.8,-.4,-.4,-.3,.4,.3]).astype(complex)
    for i,c in enumerate([.15+.05j,.1+.12j,.2,0,.1+.1j,.15+.05j]):
        j=3*(i//3)+(i+1)%3
        K[j,i]=c;K[i,j]=np.conj(c)
    E,V=np.linalg.eigh(K)
    G=(V*np.exp(.17*E))@V.T.conj();T=G.reshape(2,3,2,3)
    tr2=lambda M:np.trace(M@M)
    exact=[np.trace(G)**2,tr2(np.trace(T,axis1=0,axis2=2)),tr2(np.trace(T,axis1=1,axis2=3)),tr2(G)]
    # Norm tail bounded by 36 exp(.272) sum_{q>8}(.136)^q/q! < 3e-12.
    np.testing.assert_allclose(run(exe,model,8),exact,rtol=0,atol=8e-11)
    # At q=0 the degeneracy factor gives the classical reduced normalizers.
    D=np.diag(K).real;Z=np.exp(.17*D).reshape(2,3)
    ref=[Z.sum()**2,(Z.sum(0)**2).sum(),(Z.sum(1)**2).sum(),(Z**2).sum()]
    np.testing.assert_allclose(run(exe,model,0),ref,rtol=0,atol=1e-12)
    for tag in ['mixed2','mixed3','mixed4','flux']:
        np.testing.assert_allclose(dense(tag),dense(tag).conj().T)
    print('Empty words and orders 0 through 8 agree with the independent traces.')
def check_cycles(exe):
    # Both sites cyclic, second site reversed, one transposition with a
    # spectator copy, and a cyclic connection written in ordinary form.
    model="""2 3 0.125 2 5
2 2
2 -1 0 1 0 0 0.8 0 -0.4 0 -0.4 0 0.3 0
2 0 0 1 1 1 0.4 0 0.4 0 0.4 0 0.4 0
0 0
0.12 -1 1 2 0  1 2 0
1.7 -1 1 2 0  2 0 1
0.9 -1 1 0 2  0 1 2
0 2 0 1
"""
    X = np.array([[0.,1.],[1.,0.]])
    K = np.diag([.8,-.4,-.4,.3]) + .4*np.kron(X,X)
    e,v = np.linalg.eigh(K)
    g = (v*np.exp(.125*e))@v.T
    z = np.trace(g)
    tr3 = lambda a: np.trace(a@a@a)
    partial = g.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
    red = np.einsum('abcb->ac',g.reshape(2,2,2,2))
    refs = [z**3,tr3(g),tr3(partial),z*np.trace(red@red),tr3(g)]
    measured = run(exe,model,8)
    np.testing.assert_allclose(measured,refs,atol=2.e-11,rtol=0)
    assert abs(refs[1]-refs[2]) > 1.e-6
    print('Replica cycles, partial transpose and spectator checks passed.',
          'third moments',np.real(measured[1:3])/measured[0].real,
          'max absolute error',max(abs(measured-refs)))

if __name__=='__main__':
    check(sys.argv[1])
    check_cycles(sys.argv[1])
