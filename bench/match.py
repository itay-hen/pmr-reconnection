"""Match both direct samplers to each individual PT point-estimation budget."""
import json,csv,subprocess as sp,random,time,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
def match(exe,build,group,workers,modes):
    def task(spec):
        mode,path=spec
        d=json.loads(path.read_text())
        seed=d['seed']+({'word':2220000,'graph':4440000,'cycle':6660000}[mode])
        folder=path.parent
        model=build/str(d['n'])/(str(d['beta'])+'.txt')
        args=[exe,mode,d['n'],d['beta'],model,seed,d['seconds'],0]
        dest=folder/(mode+'.csv')
        if abs(d['seconds']+d['excluded']-d['wall'])>2.:
            raise RuntimeError(f'Check clock interruption, repeat {path} first')
        for attempt in range(8):
            begin=time.perf_counter()
            with dest.open('x') as f:sp.run(list(map(str,args)),stdout=f,check=True)
            wall=time.perf_counter()-begin
            with dest.open() as f:row=list(csv.DictReader(f))[-1]
            if abs(float(row['seconds'])/d['seconds']-1)<=.01:break
            dest.rename(folder/f'{mode}_overrun_{attempt}.csv')
        else:raise RuntimeError(f'Timing tolerance exceeded for {dest}')
        result=dict(n=d['n'],beta=d['beta'],i=d['i'],seed=seed,mode=mode,wall=wall,
                    steps=int(row['count']),seconds=float(row['seconds']),target=d['seconds'])
        (folder/(mode+'.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(folder.name,mode,result['steps'],row['S'],flush=True)
    tasks=[(mode,path) for path in sorted(group.glob('*/pt.json')) for mode in modes]
    random.Random(131213).shuffle(tasks)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(task,z) for z in tasks]):f.result()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path);p.add_argument('build',type=Path);p.add_argument('group',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--modes',nargs='+',default=['graph','word'])
    a=p.parse_args()
    match(a.exe.resolve(),a.build,a.group,a.jobs,a.modes)
