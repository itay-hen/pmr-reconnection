"""Run independent chains, keeping nonoverlapping block means."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys,csv,time
from itertools import product
# model N alpha m h beta log weight increment, warmup, blocks, sweeps/block
plan={
'qubit':('open',1,2,1,.7,1,0,1024,64,512),
'v30':('ring',3,2,3,.6,.4,.45,1024,64,512),
'v30a3':('ring',3,3,3,.6,.4,.95,1024,64,512),
'heis05':('h32',9,2,4,0,.5,.3,2048,64,512),
'heis15':('h32',9,2,4,0,1.5,.2,2048,64,512),
'heis15a3':('h32',9,3,4,0,1.5,.35,2048,64,512),
'heis5':('h32',9,2,4,0,5,.2,4096,64,512),
'chain64':('open',64,2,32,1,1,.23,4096,64,512),
'chain64a3':('open',64,3,32,1,1,.40,4096,64,512),
}
if __name__=='__main__':
    exe=Path(sys.argv[1]).resolve()
    out=Path(sys.argv[2]);extra=len(sys.argv)>4 and sys.argv[4]=='extension'
    if not extra:out.mkdir(parents=True,exist_ok=False)
    if extra:
        assert not list(out.glob('chain64a3_*'))
    jobs=[(k,v) for k,v in plan.items() if not extra or k=='chain64a3']
    def run(arg):
        (case,vals),mode,i=arg
        seed=742200+12000*list(plan).index(case)+6000*(mode=='mh')+103*i
        args=[*vals[:7],mode,*vals[7:],seed]
        t=time.monotonic()
        dest=out/f'{case}_{mode}_{i:02d}.csv'
        with dest.open('w') as f:subprocess.run([str(exe),*map(str,args)],stdout=f,check=True)
        return [case,mode,i,seed,seed%6,round(time.monotonic()-t,5)]
    with ThreadPoolExecutor(max_workers=int(sys.argv[3]) if len(sys.argv)>3 else 3) as pool:
        with (out/'runs.csv').open('a' if extra else 'w',newline='') as f:
            w=csv.writer(f)
            if not extra:w.writerow(['case','mode','run','seed','start','seconds'])
            for row in pool.map(run,product(jobs,['exact','mh'],range(12))):
                w.writerow(row);f.flush()
                if row[2]==11:print(row,flush=True)
