"""Randomized complete blocks, with independent budgets and repeatable seeds."""
import argparse,csv,io,random,subprocess as sp,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--driver',default='./timed')
    ap.add_argument('destination',type=Path)
    ap.add_argument('--cases',nargs='+',default=['mixed2','mixed3','mixed4','flux'])
    ap.add_argument('--methods',nargs='+',default=['word','pairs','endpoint','affine'])
    ap.add_argument('--jobs',type=int,default=8)
    ap.add_argument('--runs',type=int,default=64)
    ap.add_argument('--budgets',type=float,nargs='+',default=[0.5,2.0])
    ap.add_argument('--base',type=int,default=81000000)
    args=ap.parse_args()
    root=args.destination
    root.mkdir(parents=True,exist_ok=False)
    rng=random.Random(args.base)
    tasks=[]
    for h,b in enumerate(args.budgets):
        for j,c in enumerate(args.cases):
            for i in range(args.runs):
                seed=args.base+1000000*h+10000*j+103*i
                order=args.methods.copy();rng.shuffle(order)
                tasks.append((b,c,i,seed,order))
    rng.shuffle(tasks)
    def block(spec):
        b,c,i,seed,order=spec
        fn=root/f'{c}_{b}_{i:03}.csv'
        with fn.open('x') as f:
            writer=None
            for pos,method in enumerate(order):
                for attempt in range(25):
                    t=time.monotonic()
                    raw=sp.check_output([args.driver,'inputs/'+c+'.txt',method,str(b),str(seed),'4' if c.startswith('mixed') or c=='flux' else '-1'],text=True)
                    elapsed=time.monotonic()-t
                    r=next(csv.DictReader(io.StringIO(raw)))
                    valid=(float(r['seconds'])<=1.01*b and float(r['warm_seconds'])<=.11*b)
                    meta=dict(case=c,run=i,pos=pos,attempt=attempt,retained=int(valid),external=elapsed,**r)
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(meta));writer.writeheader()
                    writer.writerow(meta);f.flush()
                    if valid:break
                else:raise RuntimeError('timing tolerance '+str(fn))
        return c,b,i
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for i,v in enumerate(pool.map(block,tasks)):
            if i%16==0 or i==len(tasks)-1:print(i+1,len(tasks),v,flush=True)
if __name__=='__main__':main()
