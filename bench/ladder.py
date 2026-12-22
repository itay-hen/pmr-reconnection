"""One cold start per replicate. Always retain a returned entropy, even out of range."""
import random,os,re,subprocess as sp,time,json,argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from build import GRID
def run(folder,group,grid,R,seed,jobs):
    group.mkdir(parents=True,exist_ok=False)
    (group/'settings.txt').write_text((folder/'settings.txt').read_text())
    def task(job):
        n,b,i=job
        root=group/f'n{n}_b{b}_{i:02}'
        root.mkdir()
        k=seed+10000*GRID.index((n,b))+101*i
        begin=time.perf_counter()
        with open(root/'pt.log','w') as f:
            p=sp.run([folder/str(n)/'pt'],cwd=root,stdout=f,stderr=sp.STDOUT,
                     env=dict(os.environ,PT_BETA=str(b),PT_SEED=str(k)))
        elapsed=time.perf_counter()-begin
        log=(root/'pt.log').read_text()
        res=re.findall(r'BENCH_RESULT (\S+) (\S+) (\S+)',log)
        if not res:raise RuntimeError(str(root)+' '+log[-300:])
        s,t,excluded=map(float,res[0])
        def integers(pattern):return list(map(int,re.findall(pattern,log)))
        data=dict(n=n,beta=b,i=i,seed=k,S=s,seconds=t,excluded=excluded,wall=elapsed,rc=p.returncode,
                  warm=integers(r'WARM_TRIPS (\d+)'),trips=integers(r'round trips .*?during sampling: (\d+)'),
                  q=integers(r'max q_99.9 across all rungs = (\d+)'),
                  zeros=integers(r'\[DIAG zero-weight\] total = (\d+)'),converged=log.count('Converged at iter'))
        (root/'pt.json').write_text(json.dumps(data,indent=2)+'\n')
        return data
    tasks=[(n,b,i) for i in range(R) for n,b in grid]
    rng=random.Random(seed)
    for i in range(R):
        sl=slice(i*len(grid),(i+1)*len(grid))
        r=tasks[sl]; rng.shuffle(r); tasks[sl]=r
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures=[pool.submit(task,j) for j in tasks]
        for f in as_completed(futures):print(f.result(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8);p.add_argument('--reps',type=int,default=12)
    p.add_argument('--seed',type=int,default=6120300)
    p.add_argument('--cells',type=int,nargs='+',default=list(range(9)))
    a=p.parse_args();run(a.build.resolve(),a.out.resolve(),[GRID[k] for k in a.cells],a.reps,a.seed,a.jobs)
