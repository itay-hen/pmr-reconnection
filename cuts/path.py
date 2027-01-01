"""path.py N BETA STEPS BOND: tensor network entropies of left and right blocks after every step"""
import os
os.environ['VECLIB_MAXIMUM_THREADS']='2'
import sys,json
from mpo import evolve,moments
N,beta,steps,chi=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]);out=[]
def snap(b,dim,A,g):
    o={'beta':b}
    for a in(2,3):
        p,s=moments(dim,A,a);o[f'pre{a}']=[x/(1-a) for x in p];o[f'suf{a}']=[x/(1-a) for x in s]
    out.append(o);json.dump(out,open(f'data/tn_{N}_{chi}.json','w'));print(b,flush=True)
evolve(N,beta,steps,chi,snap=snap)
