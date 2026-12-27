"""Replica-tagged v37 moves against reduced-density-matrix ED."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import io
import os
import subprocess
import tempfile
import sys
import numpy as np
from examples import prepare,settings,cases
from analyze import reference
lib=Path(sys.argv[1]).resolve()
src=Path(__file__).resolve().with_name('direct.cpp')
with tempfile.TemporaryDirectory() as d:
    exe=Path(d)/'direct'
    subprocess.run([os.getenv('CXX','c++'),'-std=c++20','-O2','-DPMR_V37','-I',lib,src,
                    lib/'closed_proposal.cpp','-o',exe],check=True)
    for name,options in [('qubit',[]),('ring',[]),('mixed2',[]),('ring',['--timed'])]:
        model=Path(d)/'model'
        model.write_text(prepare(name))
        def chain(seed):
            r=subprocess.run([exe,model,'3000','40','1200',str(seed),*options],capture_output=True,text=True,check=True)
            assert int(r.stderr.split('v37 changes ')[1].split()[0])>0
            return np.loadtxt(io.StringIO(r.stdout),skiprows=1,delimiter=',')[:,4::3].mean(0)
        with ThreadPoolExecutor(4) as pool:
            x=np.stack(list(pool.map(chain,range(100,112))))
        dim,cuts=settings(name)
        a=cases[name][1]
        bias=(a-1)*np.log([np.prod([dim[i] for i in cut]) for cut in cuts])
        target=np.exp(bias-(a-1)*reference(name))
        # Test zero-mean linear contrasts without taking logs of noisy ratios.
        diff=x[:,1:]-x[:,0:1]*target[1:]
        se=diff.std(0,ddof=1)/np.sqrt(len(diff))
        print(name,*options,'ratio',x.mean(0)/x[:,0].mean(),'ED',target,'z',diff.mean(0)/se,flush=True)
        assert np.all(np.abs(diff.mean(0))<6*se+1e-12)
