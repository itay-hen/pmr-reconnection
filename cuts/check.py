"""check.py FOLDER CASE ... compares ln G_A at every ladder temperature with exact diagonalization"""
import json,sys,numpy as np,models as M
from run import cases
def load(folder,c,k,key='lnG'):
    R=[r for r in map(json.loads,open(f'{folder}/{c}.jsonl')) if r['subsystem']==k];R.sort(key=lambda r:r['seed']);return R
def jack(R,key='lnG'):
    x=np.array([r[key] for r in R]);p=np.array([r['re'] for r in R]);n=len(R)
    f=lambda i:x[i].mean(0)+np.log(p[i].mean(0))
    a=np.arange(n);J=np.array([f(a!=i) for i in range(n)]);return f(a>=0),np.sqrt((n-1)*J.var(0))
if __name__=='__main__':
    for c in sys.argv[2:]:
        (d,t),a,b,cuts,*_=cases[c]
        for k,A in enumerate(cuts):
            R=load(sys.argv[1],c,k)
            if len(R)<2:continue
            B=R[0]['beta'];v,e=jack(R);ex=M.exact(d,t,[A],a,B)[:,0];z=(v-ex)/e
            print(c,A,'runs',len(R),'K',len(B),'max|z| %.1f  rms z %.2f  last z %.1f err %.4f cpu %.1f'%(abs(z).max(),np.sqrt((z**2).mean()),z[-1],e[-1],np.mean([r['cpu'] for r in R])))
