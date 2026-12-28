import re,subprocess as sp,numpy as np,itertools,math
from concurrent.futures import ThreadPoolExecutor
src=open('flux.py').read().split("letters=[(r,t)")[0];exec(src)
# write the same model; bias eta
def amp(a):return ' '.join('%.17g %.17g'%(complex(x).real,complex(x).imag) for x in a)
states=list(itertools.product(range(2),range(3)))
out=['2 2 %g 4 4'%b,'2 3','2 -1 0 1 0 0 '+amp(D0[s] for s in states)]
for f,sh,g,_ in terms:out.append('2 %d 0 1 %d %d '%(g,*sh)+amp(f(s) for s in states))
for A,e in zip(cuts,eta):out.append('%.17g %d %s'%(math.log(e),len(A),' '.join(map(str,A))))
open('tiny.txt','w').write('\n'.join(out)+'\n')
letters=[(r,t) for r in(0,1) for t in range(3)];pi={}
for q in range(3):
    for w in itertools.product(letters,repeat=q):
        for z in itertools.product(states,states):
            for k,A in enumerate(cuts):
                if recon(z,w,A)==z:
                    v=eta[k]*L(z,w)
                    if v>0:pi['%d|%d%d%d%d|%s'%(k,*z[0],*z[1],''.join('%d%d'%l for l in w))]=v
K=list(pi);p=np.array([pi[k] for k in K]);p/=p.sum()
def go(a):
    o=dict(l.rsplit(' ',1) for l in sp.run(['nice','./hist','tiny.txt',str(a[0]),str(a[1]),'400000'],capture_output=True,text=True,check=True).stdout.splitlines());assert set(o)<=set(K);return np.array([int(o.get(k,0)) for k in K],float)
R=32
for f in(0,.25,1):
    with ThreadPoolExecutor(4) as e:H=np.array(list(e.map(go,[(f,8100000+i+1000*int(100*f)) for i in range(R)])))
    fr=H.mean(0)/H.sum(1).mean();d=H-H.sum(1)[:,None]*p;z=d.mean(0)/(d.std(0,ddof=1)/np.sqrt(R));big=p>1e-4
    # pooled groups by (connection, word length)
    print('f',f,'states',len(K),'seen',(H.sum(0)>0).sum(),'tested',big.sum(),'z rms %.3f (t31 expectation %.3f) max %.2f'%(np.sqrt((z[big]**2).mean()),np.sqrt(31/29),abs(z[big]).max()),'max rel dev %.4f'%abs(fr[big]/p[big]-1).max())
