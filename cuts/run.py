"""run.py OUTPUT_FOLDER PROCESSES CASE [CASE ...]. Finished runs are kept and skipped."""
import json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import models as M
pre=lambda ks:[()]+[tuple(range(k)) for k in ks]
five=[(),(1,),(1,3),(0,2),(0,1,3),(0,1,2,3)]
# model, alpha, beta, subsystems, runs, sweeps, first seed, options
cases={
 'test_mixed':(M.mixed(4,.48),3,.75,five,24,4000,100000,[]),
 'test_alt':(M.alternating(4),3,1.5,pre([1,2,3,4]),24,4000,110000,[]),
 'test_heis':(M.heisenberg(2,2),2,1.,[(),(0,),(0,1),(0,3),(0,1,2,3)],24,4000,120000,[]),
 'test_heis23':(M.heisenberg(3,2),3,.5,[(),(0,1),(0,1,3,4)],24,4000,130000,[]),
 'test_ising':(M.ising(6,1.),2,1.,pre([1,3,6]),24,4000,140000,[]),
}
if (Path(__file__).parent/'cases_paper.py').exists():
    from cases_paper import paper,more;cases.update(paper)
else:more={}
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True);jobs=[]
    for c in sys.argv[3:]:
        (d,t),a,b,cuts,R,S,seed,opt=cases[c];(out/f'{c}.txt').write_text(M.text(d,a,b,t,cuts))
        f=out/f'{c}.jsonl';done={(r['subsystem'],r['seed']) for r in map(json.loads,f.read_text().splitlines())} if f.exists() else set()
        jobs+=[(c,k,seed+1000*k+i,S,opt) for i in range(R) for k in range(len(cuts)) if (k,seed+1000*k+i) not in done]
        jobs+=[(c,k,s+i,S,opt) for k,s,n in more.get(c,[]) for i in range(n) if (k,s+i) not in done]
    jobs.sort(key=lambda j:j[2]%1000)  # all cases advance together
    def go(j):
        c,k,s,S,opt=j;p=subprocess.run(['nice','-n','10',str(Path(__file__).resolve().parent/'build/cuts'),str(out/f'{c}.txt'),str(k),str(s),str(S),*opt],capture_output=True,text=True)
        assert p.returncode==0,(j,p.stderr)
        with open(out/f'{c}.jsonl','a') as f:f.write(p.stdout)
    with ThreadPoolExecutor(int(sys.argv[2])) as ex:list(ex.map(go,jobs))
