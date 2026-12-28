import glob,csv
from ana import *
w=csv.writer(open('summary.csv','w'));w.writerow('kind N beta alpha k value error reference'.split())
for t in sorted(glob.glob('mix_*.json')):
    m,f,se,X=result(t[:-5]);N=m['N'];r=reference(N,m['beta'],m['alpha'],len(f))
    for i in range(len(f)):
        kind,k=('S',i+1) if i<N else ('Sright',i+1-N) if i<2*N else ('I',i+1-2*N)
        w.writerow([kind,N,m['beta'],m['alpha'],k,repr(float(f[i])),repr(float(se[i])),repr(float(r[i]))])
