"""usage: run.py MIXED_BINARY PAIRS_INPUT_DIR OUT_DIR [workers]. Runs PROTOCOL.md; one raw csv per arm and case."""
import subprocess as sp,sys,random,os,time
from concurrent.futures import ThreadPoolExecutor
exe,D,O=sys.argv[1:4];W=int(sys.argv[4]) if len(sys.argv)>4 else 4
cases=['mixed2','mixed3','mixed4','flux'];F=['0','0.05','0.1','0.25','0.5','1'];os.makedirs(O,exist_ok=True)
J=[('main',c,f,50000000+1000000*k+101*i) for k,c in enumerate(cases) for f in F for i in range(160)]
J+=[('bad','flux',f,900301) for f in F]+[('escape','flux',f,70000000+i) for f in F for i in range(200)]
random.Random(1).shuffle(J)   # interleave arms so machine load is shared evenly
def go(j):
    t,c,f,s=j;p=f'{D}/{c}.txt'
    a={'main':['8192','128','1024',str(s),'4'],'bad':['2000','25','1000',str(s),'4'],'escape':['200000','1','1','900301','4','12000',str(s)]}[t]
    r=sp.run(['nice','-n','10',exe,p,f,*a],capture_output=True,text=True)
    return j,r.returncode,r.stdout,r.stderr
t0=time.time();out={}
with ThreadPoolExecutor(W) as e:
    for n,(j,rc,o,err) in enumerate(e.map(go,J)):
        if rc:print('FAILED',j,err,flush=True)
        out[j]=o
        if n%400==0:print(n,len(J),round(time.time()-t0),flush=True)
for t in('main','bad','escape'):
    for c in cases:
        for f in F:
            q=sorted(j for j in out if j[:3]==(t,c,f))
            if q:
                with open(f'{O}/{t}_{c}_f{f}.csv','w') as h:
                    for j in q:
                        L=out[j].splitlines()
                        if j is q[0]:h.write('seed,'+(L[0] if t!='escape' else 'start_odd,steps,still_odd')+'\n')
                        for l in (L if t=='escape' else L[1:]):h.write(f'{j[3]},{l}\n')
print('done',len(out),round(time.time()-t0))
