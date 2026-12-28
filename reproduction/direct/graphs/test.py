"""Deterministic checks independent of the Monte Carlo estimates."""
import numpy as np
from pathlib import Path
from analyze import ed,fermion
from analyze import spectra
def true(b,a):
    e=spectra('h32',9,0)[0]
    logz=np.log(np.exp(-b*e).sum())
    if a==1:return logz
    return a*logz+(1-a)*ed('h32',9,a,4,0,b)[-1]
from math import log,factorial,exp
from itertools import product

# beta, ln Z1, ln Z2, ln Z3, H32 recipe_sweep_job.sh
for b,z1,z2,z3 in [(.3,8.001760484,14.191497094,20.868126495),
                     (.5,10.815540247,20.408081464,30.426252169),
                     (1.5,29.196913495,57.534583095,86.200934267),
                     (3.,57.685090964,114.515063808,171.672570759),
                     (5.,95.679692357,190.504275908,285.656391279)]:
    np.testing.assert_allclose([true(b,a) for a in (1,2,3)],[z1,z2,z3],rtol=0,atol=1e-9)
np.testing.assert_allclose(np.exp(-ed('ring',3,2,3,.6,.4)),[.5213922,.3294934,.2308951],rtol=0,atol=5e-8)
for a,h,b in [(2,1,1),(3,.6,.4),(2,.7,3)]:
    np.testing.assert_allclose(fermion(8,a,8,h,b),ed('open',8,a,8,h,b),rtol=0,atol=1e-11)
# Geometric gap probabilities times the Poisson filter, summed over a short
# word with coincident, distinct and zero nodes. Compare against exp(beta T)
# via its positive Taylor series (upper bidiagonal matrix T).
for nodes in [[2.,2.],[.2,1.3,0.],[0.],[1.,.8,1.]]:
    t=.65;lam=5.;q=len(nodes)-1;x=np.array(nodes)
    T=np.diag(x)+np.diag(np.ones(q),1)
    Y=np.eye(q+1);B=Y.copy()
    for n in range(1,50):
        Y=Y@T*(t/n);B+=Y
    m=int(t*lam)
    peak=exp(-t*lam)*(t*lam)**m/factorial(m)
    prob=0.
    for r in product(range(16),repeat=q+1):
        n=q+sum(r)
        proposal=np.prod((1-x/lam)*(x/lam)**r)
        filt=exp(-t*lam)*(t*lam)**n/factorial(n)/peak
        prob+=proposal*filt
    predicted=B[0,-1]*np.prod(lam-x)*exp(-t*lam)/(lam*peak)
    np.testing.assert_allclose(prob,predicted,rtol=1e-12)
print('Passed H32 (15 ln Z), v30 (3 purities), open-chain SVD (24 entropies), and Poisson-filter checks.')

# The scaled DD is a density of a sum of exponentials evaluated at its
# mean when lambda solves the scale equation. Use a phase-type matrix
# and a separate power-series evaluation of the DD to check the identity.
from scipy.optimize import brentq
from scipy.linalg import expm
from scipy.stats import poisson
for x,beta in [([0.],1.),([0.,0.,0.],.3),([1.,2.,3.],1.),
               ([0.,1.,1.,9.],3.),([2.,2.,2.,2.,2.],.75)]:
    x=np.array(x)
    lam=brentq(lambda l: np.sum(1./(l-x))-beta,
               x.max()+.5/beta,x.max()+2.*len(x)/beta,xtol=1.e-14)
    rates=lam-x
    T=np.diag(-rates)+np.diag(rates[:-1],k=1)
    density=expm(beta*T)[0,-1]*rates[-1]
    U=np.diag(x)+np.diag(np.ones(len(x)-1),1)
    power=dd=np.eye(len(x))
    for j in range(1,160):
        power=power@U*(beta/j)
        dd=dd+power
    scaled=dd[0,-1]*np.prod(rates)*np.exp(-lam*beta)
    np.testing.assert_allclose(density,scaled,atol=1.e-12,rtol=1.e-11)
    sigma=np.linalg.norm(1./rates)
    peak=poisson.pmf(int(lam*beta),lam*beta)
    attempts=lam*peak/density
    assert 1.-1.e-12 <= attempts <= np.sqrt(2.*np.pi*np.e)*lam*sigma*peak+1.e-12
print('Scaled DD density and rejection bound checks passed.')
