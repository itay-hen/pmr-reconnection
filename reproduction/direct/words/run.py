"""Run fresh independent PMR chains with archived parameters and seeds."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from examples import cases,prepare
import subprocess,sys,csv

def campaign(exe,out,workers):
    out.mkdir(parents=True,exist_ok=False)
    for c in cases:(out/f'{c}.txt').write_text(prepare(c))
    def run(job):
        c,i=job
        seed=102000+9000*list(cases).index(c)+103*i
        args=[8192,128,1024,seed]
        with (out/f'{c}_{i:02d}.csv').open('w') as f:
            subprocess.run([str(exe),str(out/f'{c}.txt'),*map(str,args)],stdout=f,check=True)
        return [c,i,*args]
    with ThreadPoolExecutor(max_workers=workers) as pool, (out/'runs.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['case','run','warm','blocks','steps','seed'])
        for row in pool.map(run,[(c,i) for c in cases for i in range(24)]):
            w.writerow(row);f.flush()
            if row[1]==23:print(row,flush=True)
if __name__=='__main__':campaign(Path(sys.argv[1]).resolve(),Path(sys.argv[2]),int(sys.argv[3]))
