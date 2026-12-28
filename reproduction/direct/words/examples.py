"""Generate input tables. Independent dense reference matrices in analyze.py."""
from itertools import product
import numpy as np
from pathlib import Path
from math import prod,log
import sys
# kind, replica order, beta, flux
cases={'qubit':('qubit',2,1.,0.),'ring':('ring',2,.4,0.),
       'mixed2':('mixed',2,.75,0.),'mixed3':('mixed',3,.75,0.),
       'mixed4':('mixed',4,.75,0.),'flux':('mixed',3,.75,.48)}
def settings(case):
    kind,a,b,phi=cases[case]
    if kind=='qubit':return [2],[(),(0,)]
    if kind=='ring':return [2]*3,[(),(0,),(0,1),(0,1,2)]
    return [2,3,2,3],[(),(1,),(1,3),(0,2),(0,1,3),(0,1,2,3)]

def prepare(case):
    kind,a,b,phi=cases[case]
    dim,cuts=settings(case)
    lines=[]
    def add(group,sites,shift,f):
        entries=[complex(f(*v)) for v in product(*(range(dim[i]) for i in sites))]
        data=[len(sites),group,*sites,*shift]
        for z in entries:data.extend((z.real,z.imag))
        lines.append(' '.join(map(str,data)))
    if kind=='qubit':
        add(0,[0],[1],lambda i:.7)
    if kind=='ring':
        for i in range(3):
            add(-1,[i,(i+1)%3],[0,0],lambda x,y:(1-2*x)*(1-2*y))
            add(i,[i],[1],lambda x:.6)
    if kind=='mixed':
        for i in range(4):
            j=(i+1)%4
            add(-1,[i,j],[0,0],lambda x,y:.35*(1-2*x/(dim[i]-1))*(1-2*y/(dim[j]-1)))
        add(-1,[0],[0],lambda x:.2*(1-2*x))
        add(-1,[3],[0],lambda x:-.17*(1-x))
        for i in [0,2]:add(i,[i],[1],lambda x:.45)
        for direction in [1,-1]:
            for i in [1,3]:
                add(i,[i],[direction%3],lambda x:.4*np.exp(1j*direction*phi))
            add(4,[0,1,2,3],[1,direction%3,1,0],lambda w,x,y,z:.22*(z==0))
    head=[f'{len(dim)} {a} {b} {len(lines)} {len(cuts)}',' '.join(map(str,dim))]
    for c in cuts:lines.append(' '.join(map(str,[(a-1)*log(prod(dim[i] for i in c)),len(c),*c])))
    return '\n'.join(head+lines)+'\n'
if __name__=='__main__':
    p=Path(sys.argv[1]);p.mkdir(exist_ok=True)
    for case in cases:(p/(case+'.txt')).write_text(prepare(case))
