"""Generic collective moves on the mixed systems. See also paired_test.cpp."""
import sys,csv,subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from examples import prepare,settings,cases
from analyze import reference
names=['mixed2','mixed3','mixed4','flux']
R=24
def run(root,exe,workers,seed):
    root.mkdir(exist_ok=False,parents=True)
    for name in names:(root/(name+'.txt')).write_text(prepare(name))
    def job(p):
        i,j=p
        name=names[j]
        with (root/f'{name}_{i:02}.csv').open('x') as f:
            sp.run([exe,root/(name+'.txt'),'8192','128','1024',str(seed+j*10000+103*i),'--pairs-only'],stdout=f,check=True)
        print(name,i,flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(job,[(i,j) for i in range(R) for j in range(len(names))]))
def analyze(root):
    with (root/'summary.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow('case alpha k subset S SE reference z half_z start_z phase im imSE accept seam word both weight'.split())
        for name in names:
            assert (root/(name+'.txt')).read_text()==prepare(name)
            x=np.stack([np.loadtxt(root/f'{name}_{i:02}.csv',delimiter=',',skiprows=1) for i in range(R)])
            assert x.shape==(R,128,25)
            p=x[:,:,7::3];v=x[:,:,8::3];imag=x[:,:,9::3]
            np.testing.assert_allclose(p.sum(-1),x[:,:,3],atol=1.e-12)
            dim,cuts=settings(name);a=cases[name][1]
            bias=(a-1)*np.log([np.prod([dim[i] for i in cut]) for cut in cuts])
            if name!='flux':np.testing.assert_allclose(p,v,rtol=0,atol=1.e-13)
            def ent(y):
                assert np.min(y)>0
                return (bias-np.log(y/y[...,0:1]))/(a-1)
            def jk(y):
                t=y.mean(1)
                return ent(t.sum(0)-t)
            def se(y):return y.std(0)*np.sqrt(len(y)-1)
            ref=reference(name);est=ent(v.mean((0,1)));err=se(jk(v))
            first,second=np.split(v,2,axis=1)
            half=ent(first.mean((0,1)))-ent(second.mean((0,1)))
            hs=se(jk(first)-jk(second))
            q,r=v[::2],v[1::2]
            diff=ent(q.mean((0,1)))-ent(r.mean((0,1)))
            es=np.hypot(se(jk(q)),se(jk(r)))
            for k in range(1,len(cuts)):
                row=[name,a,k,'+'.join(map(str,cuts[k])),est[k],err[k],ref[k],(est[k]-ref[k])/err[k],
                     half[k]/hs[k],diff[k]/es[k],v[:,:,k].mean()/p[:,:,k].mean(),imag[:,:,k].mean(),
                     imag[:,:,k].mean(1).std(ddof=1)/np.sqrt(R),*x[:,:,[1,4,5,6,3]].mean((0,1))]
                out.writerow(row);print(*row[:4],*[round(y,6) for y in row[4:]])
if __name__=='__main__':
    args=sys.argv[1:]
    repeat='--repeat' in args
    if repeat:
        args.remove('--repeat')
        names=['mixed3','mixed4']
    root=Path(args[0])
    if len(args)>1:run(root,Path(args[1]).resolve(),int(args[2]),3141000 if repeat else 2718000)
    analyze(root)
