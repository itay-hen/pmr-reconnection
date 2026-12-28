"""usage: diagnose.py DIAG_BINARY flux.txt OUT_CSV. Pairs-only runs split into frozen and other blocks."""
import numpy as np,subprocess as sp,sys
from concurrent.futures import ThreadPoolExecutor
exe,P,O=sys.argv[1:4]
def go(s):
    L=sp.run(['nice','-n','10',exe,P,'2000','25','1000',str(s)],capture_output=True,text=True,check=True).stdout.splitlines()
    return s,L
seeds=[900301]+[960001+i for i in range(119)]
with ThreadPoolExecutor(6) as e:R=list(e.map(go,seeds))
open(O,'w').write('seed,'+R[0][1][0]+'\n'+''.join(f'{s},{l}\n' for s,L in R for l in L[1:]))
h=R[0][1][0].split(',');A=np.array([list(map(float,l.split(','))) for _,L in R for l in L[1:]]);t=A[:,3]<.05
print('blocks',len(A),'frozen',t.sum(),'runs with one',sum(any(float(l.split(',')[3])<.05 for l in L[1:]) for _,L in R))
for i,n in enumerate(h[1:],1):print('%-7s frozen %.5g other %.5g all %.5g'%(n,A[t][:,i].mean(),A[~t][:,i].mean(),A[:,i].mean()))
o=A[:,h.index('odd4')]>.9;print('odd>90%% blocks: %d, mean change %.3f; odd<10%%: %d, mean change %.3f'%(o.sum(),A[o,3].mean(),(A[:,h.index('odd4')]<.1).sum(),A[A[:,h.index('odd4')]<.1,3].mean()))
