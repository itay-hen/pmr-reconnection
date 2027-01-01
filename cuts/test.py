"""Compiles the sampler, sums all short sequences, and compares small systems with exact diagonalization."""
import os,subprocess as sp,sys,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent;os.chdir(root);(root/'build').mkdir(exist_ok=True)
sp.run([os.environ.get('CXX','c++'),'-std=c++20','-O3','-Wall','-Wextra','cuts.cpp','-o','build/cuts'],check=True)
enum=sp.Popen([sys.executable,'enumerate.py'])
import models as M
from check import load,jack
from run import cases
names=[c for c in cases if c.startswith('test')];worst=0.
with tempfile.TemporaryDirectory() as t:
    sp.run([sys.executable,'run.py',t,str(os.cpu_count() or 1),*names],check=True)
    for c in names:
        (d,terms),a,b,cuts,*_=cases[c]
        for k,A in enumerate(cuts):
            R=load(t,c,k);v,e=jack(R);x=M.exact(d,terms,[A],a,R[0]['beta'])[:,0];z=(v-x)[-1]/e[-1];worst=max(worst,abs(z))
            print(c,A,'ln G %.4f(%.4f) exact %.4f, %.1f errors'%(v[-1],e[-1],x[-1],z))
assert enum.wait()==0,'enumeration'
assert worst<5,worst
print('cuts: all checks passed, largest deviation %.1f estimated errors'%worst)
