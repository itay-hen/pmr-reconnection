"""tnlnz.py N BETA STEPS BOND: ln Z of the alternating chain from the tensor network"""
import os
os.environ['VECLIB_MAXIMUM_THREADS']='2'
import sys,json,numpy as np
from mpo import evolve
N,beta,steps,chi=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]);out=[]
def snap(b,dim,A,g):
    v=np.ones(1)
    for a in A:v=v@np.einsum('lkkr->lr',a)
    out.append([b,float(np.log(v[0])+g)]);json.dump(out,open(f'data/tnlnz_{N}.json','w'))
evolve(N,beta,steps,chi,snap=snap)
