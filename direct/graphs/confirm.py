"""Independent follow-up on the largest endpoint residual and start split."""
import sys, subprocess, time, csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from itertools import product
from run import plan
if __name__=='__main__':
    dest=Path(sys.argv[2]);dest.mkdir(exist_ok=False)
    configs=[('heis5','mh'),('heis15','exact'),('v30','exact'),('heis5','exact'),('heis05','exact')]
    def task(j):
        (case,mode),i=j
        seed=2820000+6000*configs.index((case,mode))+103*i
        args=[*plan[case][:7],mode,8192,128,1024,seed]
        t=time.monotonic()
        with open(dest/f'{case}_{mode}_{i:02d}.csv','w') as f:
            subprocess.run([sys.argv[1],*map(str,args)],stdout=f,check=True)
        return [case,mode,i,seed,seed%6,round(time.monotonic()-t,5)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        with (dest/'runs.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['case','mode','run','seed','start','seconds'])
            for row in pool.map(task,product(configs,range(24))):
                w.writerow(row);f.flush()
                if row[2]==23: print(row,flush=True)
