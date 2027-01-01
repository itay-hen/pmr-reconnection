"""Compile the standalone PMR samplers and exercise the direct and collective estimators."""
from pathlib import Path
import os,subprocess as sp,sys
root=Path(__file__).resolve().parent
build=root/'build'
build.mkdir(exist_ok=True)
for name in ['direct/words/direct','direct/words/enumerate','direct/graphs/thermal','bench/timed']:
    sp.run([os.environ.get('CXX','c++'),'-std=c++20','-O3','-Wall','-Wextra',
            root/(name+'.cpp'),'-o',build/Path(name).name],check=True)
for path,args in [('direct/words/test',[build/'enumerate']),('direct/graphs/test',[]),
                  ('direct/controls/two_spin',[]),('bench/validate',[build]),('cuts/test',[])]:
    sp.run([sys.executable,root/(path+'.py'),*args],check=True)
