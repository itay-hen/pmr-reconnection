"""Independent regression and detailed balance checks for the tested PMR kernels."""
import subprocess as sp
import itertools,math,io,sys
from pathlib import Path
import numpy as np
from build import SIZES,GRID,inputs,bonds
from evaluate import spectrum,exact
from scipy.linalg import expm
from math import factorial as fact, comb
build=Path(sys.argv[1]).resolve()
# Reconstruct the input tables by direct application. Compare with the
# physical Pauli model under on-site Y rotations and a traced density matrix.
def check_input(n,b):
    model=inputs(n,b)
    text=model.splitlines()
    N,a,inv,nt,ns=text[0].split()
    K=np.zeros((2**n,)*2)
    bits=np.arange(1<<n)
    for line in text[2:2+int(nt)]:
        length,family,i,j,u,v,*z=map(int,line.split())
        assert length==2 and not any(z[1::2])
        idx=2*((bits>>i)&1)+((bits>>j)&1)
        K[bits^(u<<i)^(v<<j),bits]+=np.array(z[::2])[idx]
    e,v=spectrum(n)
    H=(v*e)@v.T
    width,A=SIZES[n]
    mask=sum(1<<i for i in range(n) if (i%width+i//width)%2)
    sign=np.array([(-1)**((i&mask).bit_count()) for i in bits])
    np.testing.assert_allclose(K,-H[np.ix_(bits^mask,bits^mask)]*np.outer(sign,sign),atol=1.e-12)
    assert list(map(int,text[-1].split()[2:]))==A
    assert abs(float(text[-1].split()[0])-.35*len(A))<1.e-12
    # Independent partial trace by a scatter-index matrix, with no axis transposes.
    B=[i for i in range(n) if i not in A]
    def pack(bits,labels):return sum(((bits>>k)&1)<<v for v,k in enumerate(labels))
    tab=np.empty((1<<len(A),1<<len(B)),int)
    tab[pack(bits,A),pack(bits,B)]=bits
    G=expm(b*K)
    red=sum(G[np.ix_(ix,ix)] for ix in tab.T)/np.trace(G)
    np.testing.assert_allclose(-math.log(np.trace(red@red)),exact(n,b),atol=1.e-11,rtol=0.)
    (build/f'n{n}_b{b}.txt').write_text(model)

for n,b in GRID:check_input(n,b)
print('All nine Hamiltonian rotations, cuts and reduced traces agree.')
# Check the Hastings factor by explicitly counting orderings of the block
# and interleavings with all other copies. Include empty blocks both ways.
for l in range(2,8):
    for h in range(l+1):
        k=l-h
        for extra,rest in itertools.product(range(6),repeat=2):
            a=h+extra;ap=k+extra
            beta=.43
            rates=1.1+np.arange(l)*.21
            def target(j,prod):return beta**(rest+j)*prod/fact(rest+j)
            def proposal(j,z):return 1./((extra+1)*fact(z)*comb(rest+j,j))
            coef=target(ap,np.prod(rates[h:]))*proposal(a,h)/(target(a,np.prod(rates[:h]))*proposal(ap,k))
            log=(k-h)*math.log(beta)+math.lgamma(a+1)-math.lgamma(ap+1)+math.lgamma(k+1)-math.lgamma(h+1)
            log+=sum(map(math.log,rates[h:]))-sum(map(math.log,rates[:h]))
            assert abs(math.log(coef)-log)<2.e-13
print('Cycle proposal and its reverse agree for 1188 multiplicity checks.')
# Check the actual sampler for a short plaquette and two starts. The test
# deliberately includes on-site equality constraints and odd bond counts.
def read(args):
    return np.loadtxt(io.StringIO(sp.check_output(list(map(str,args)),text=True)),delimiter=',',skiprows=1)
for n,b in [(4,.3),(6,.3),(9,.3)]:
    f=build/f'n{n}_b{b}.txt'
    for mode in ['graph','cycle']:
        count=131072
        est=[]
        for seed in [163215,163216,163217,163218]:
            run=read([build/'timed',mode,n,b,f,seed,1,count])[-1]
            assert int(run[0])==count
            if mode=='cycle':
                blocks=read([build/'direct',f,8192,32,count//32,seed,'--cycles'])
                result=.35*(n//2)-np.log(blocks[:,-2].sum()/blocks[:,4].sum())
                np.testing.assert_allclose(result,run[-1],atol=1.e-9,rtol=0)
            est.append(run[-1])
        diff=abs(np.mean(est)-exact(n,b))
        assert diff<(.03 if mode=='graph' else .18),(n,b,mode,diff)
        print('Smoke test',n,b,mode,'mean',np.mean(est),'ED',exact(n,b))
print('Direct checks passed.')

# If omega were lost, both the measured and conditional sums would be 1
# on every graph. This is a regression check independent of fitting errors.
for mode in ['weighted','exact']:
    x=read([build/'thermal','open',8,2,4,1,1,.23,mode,512,64,256,440400])
    np.testing.assert_allclose(x[:,5:10].sum(1),1.,atol=1.e-12)
    weights=x[:,10:].sum(1)
    if mode=='weighted':
        assert weights.std()>1.e-6 and abs(weights.mean()-1.)<.05
    else:np.testing.assert_allclose(weights,1.,atol=1.e-12)
print('Pre-acceptance graph weights passed.')
