"""Direct sampler for the open chain of alternating spins 1/2 and 1. Biases come from preliminary simulations only."""
import sys,subprocess,json,numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from math import log,prod
import model
def cuts(N,a):
    if N>16:return [()]+[tuple(range(k)) for k in range(1,N+1)]   # long chains: left blocks only
    pre=[tuple(range(k)) for k in range(1,N+1)]
    return [()]+pre+[tuple(range(k,N)) for k in range(N-1,0,-1)]   # prefixes 1..N, suffix sizes 1..N-1
def table(name,N,beta,a,eta):
    c=cuts(N,a);model.write(name,N,beta,a,c,0.)
    L=Path(name).read_text().splitlines();n=len(c)
    for j in range(n):
        w=L[len(L)-n+j].split();w[0]=repr(float(eta[j]));L[len(L)-n+j]=' '.join(w)
    Path(name).write_text('\n'.join(L)+'\n')
def run(name,warm,blocks,steps,seed,out):
    r=subprocess.run(['nice','-n','19','./fast',name,*map(str,(warm,blocks,steps,seed))],capture_output=True,text=True)
    assert not r.stderr,r.stderr
    Path(out).write_text(r.stdout);return out
def load(o,n):
    d=np.loadtxt(o,delimiter=',',skiprows=1);return d[:,3+1::3][:,:n],d   # re columns
def entropy(re,eta,a):
    s=re.sum(0) if re.ndim>1 else re
    return (np.log(s[1:]/s[0])-(eta[1:]-eta[0]))/(1-a)
def tune(tag,N,beta,a,seed,ex,rounds,steps):
    dim=[2,3]*(N//2);c=cuts(N,a);ld=np.array([sum(log(dim[i]) for i in x) for x in c]);eta=(a-1)*ld*max(.4,1-.33*beta)
    for q in range(rounds):
        n=f'{tag}_t{q}.txt';table(n,N,beta,a,eta)
        fs=list(ex.map(lambda s:run(n,steps//4,10,steps//10,s,f'{tag}_t{q}_{s}.csv'),range(seed+100*q,seed+100*q+4)))
        re=sum(load(f,len(c))[0].mean(0) for f in fs)
        w=re/re.sum();eta=eta-np.log(np.maximum(w,w.max()*1e-3)*len(c));eta-=eta[0]
    return eta
if __name__=='__main__':
    N,beta,a,seed=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]);R,blocks,steps,J,ts=map(int,sys.argv[5:10])
    tag=f'mix_N{N}_b{beta}_a{a}';c=cuts(N,a)
    with ThreadPoolExecutor(J) as ex:
        eta=tune(tag,N,beta,a,seed,ex,5,ts);n=tag+'.txt';table(n,N,beta,a,eta)
        list(ex.map(lambda i:run(n,blocks*steps//8,blocks,steps,seed+1000+i,f'{tag}_{i:02d}.csv'),range(R)))
    json.dump({'N':N,'beta':beta,'alpha':a,'seed':seed,'runs':R,'blocks':blocks,'steps':steps,'log_eta':list(eta)},open(tag+'.json','w'))
