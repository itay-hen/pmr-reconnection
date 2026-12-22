"""Build the v32 data figures from raw results, or run the independent experiments."""
from pathlib import Path
import argparse,os,subprocess as sp,sys
root=Path(__file__).resolve().parent
build=root/'build'
os.environ.setdefault('MPLCONFIGDIR',str(build/'mpl-cache'))
def script(name,*args):
    sp.run([sys.executable,root/(name+'.py'),*map(str,args)],check=True)

def simulations(results,fresh):
    if fresh:
        results.mkdir(parents=True,exist_ok=False)
        script('verify')
        script('direct/words/run',build/'direct',results/'words',4)
        script('direct/graphs/run',build/'thermal',results/'data',4)
        script('direct/graphs/confirm',build/'thermal',results/'followup')
    script('direct/words/analyze',results/'words')
    for group in ('data','followup'):
        script('direct/graphs/analyze',results/group)
    exe=[build/'thermal'] if fresh else []
    script('direct/graphs/weighted',results/'pmrgraph',*exe)
    script('direct/graphs/check_chain',results/'long',*exe)
    script('direct/graphs/check_chain',results/'repeat3',*exe,'--repeat3')
    script('direct/figures_v32',results,results/'figures')
    script('direct/diagrams_v32',results/'figures')

def compare(results,base,workers):
    folder=results/'comparison'
    if base is not None:
        folder.mkdir(parents=True,exist_ok=False)
        script('verify')
        for kind,options in [('grid',[8,1,1600,192]),('standard',[32,64,32000,40])]:
            script('bench/build',base,folder/kind,'--settings',*options)
    for name,kind,cells,reps,seed in [('short','grid',range(9),12,6120300),
                  ('control','standard',[7],8,7320300),('long','standard',[1,4,6],8,7320300)]:
        dest=folder/name
        if base is not None:
            script('bench/ladder',folder/kind,dest,'--cells',*cells,'--reps',reps,'--seed',seed,'--jobs',workers)
            script('bench/match',build/'timed',folder/kind,dest,'--modes','graph',*(['word'] if name=='short' else []),'--jobs',workers)
            script('bench/match',build/'timed',folder/kind,dest,'--modes','cycle','--jobs',workers)
        script('bench/evaluate',dest,'graph','cycle',*(['word'] if name=='short' else []))
    script('bench/plots_v32',folder,results/'figures')
    script('bench/summarize',folder)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['analyze','direct','compare','plots'])
    p.add_argument('results',type=Path)
    p.add_argument('--base',type=Path,help='Local checkout containing the pinned external source commit')
    p.add_argument('--jobs',type=int,default=8)
    a=p.parse_args()
    results=a.results.resolve()
    if a.action=='compare' and not a.base:p.error('compare needs --base')
    if a.action in ['direct','analyze']:simulations(results,a.action=='direct')
    if a.action in ['compare','analyze','plots']:compare(results,a.base if a.action=='compare' else None,a.jobs)
