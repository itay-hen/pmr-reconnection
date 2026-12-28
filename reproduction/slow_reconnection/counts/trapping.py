"""Slow-reconnection check behind Table II and Appendix B.2 of qmc_renyiEE_v36.
usage: trapping.py COLLECTIVE_BINARY RESULTS_DIR OUT_DIR
COLLECTIVE_BINARY and RESULTS_DIR come from the archive renyi_reproduction_v34."""
import subprocess as sp,numpy as np,math,glob,sys,csv
from concurrent.futures import ThreadPoolExecutor
exe,D,O=sys.argv[1:4];ref=1.7532156715
def go(j):
    k,m,s,w,b,n,f=j
    o=sp.run([exe,f,w,b,n,str(s)]+(['--pairs-only'] if m=='pairs' else []),capture_output=True,text=True,check=True)
    x=np.array([list(map(float,l.split(','))) for l in o.stdout.splitlines()[1:]]);r=x[:,8::3].mean(0)
    return [k,m,s,(2*math.log(9)-math.log(r[2]/r[0]))/2,x[:,4].min(),int((x[:,4]<.05).sum()),int((x[:,4]==0).sum()),x[:,1].mean()]
J=[('fig10_protocol',m,20260000+103*i,'4096','64','512',D+'/tables/flux.txt') for i in range(160) for m in('pairs','auto')]
J+=[('long_blocks','pairs',900000+7*i,'2000','25','1000',D+'/pairs/flux.txt') for i in range(160)]
with ThreadPoolExecutor(10) as ex:R=list(ex.map(go,J))
with open(O+'/fresh_runs.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('series sets seed S3_13 min_connection_change blocks_below_5pct blocks_zero_change mean_acceptance'.split());w.writerows(R)
for k,m in(('fig10_protocol','pairs'),('fig10_protocol','auto'),('long_blocks','pairs')):
    q=[r for r in R if r[:2]==[k,m]];z=max(q,key=lambda r:abs(r[3]-ref));print(k,m,len(q),'runs below 5%:',sum(r[5]>0 for r in q),'zero:',sum(r[6]>0 for r in q),'largest deviation: seed',z[2],'S %.4f'%z[3],'slow blocks',z[5])
with open(O+'/archived_runs.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('set runs slow_blocks longest accept_slow pall_slow pall_other q_slow q_other'.split())
    for m in('mixed2','mixed3','mixed4','flux'):
        A=np.array([np.genfromtxt(g,delimiter=',',skip_header=1) for g in sorted(glob.glob(D+'/pairs/'+m+'_*.csv'))]);t=A[:,:,4]<.05;L=0
        for row in t:
            c=0
            for v in row:c=c+1 if v else 0;L=max(L,c)
        a=[m,t.any(1).sum(),t.sum(),L]+[round(float(v),4) for v in(A[:,:,1][t].mean(),A[:,:,22][t].mean(),A[:,:,22][~t].mean(),A[:,:,2][t].mean(),A[:,:,2][~t].mean())];w.writerow(a);print(*a)
