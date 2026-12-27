"""Compare equal-time error ratios across independent 32-rung groups."""
import csv
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent/'results'/'comparison'
rng=np.random.default_rng(613452)
gains={}
for name in ['control','long']:
    with (p/name/'estimates.csv').open() as f: rows=list(csv.DictReader(f))
    for key in sorted({(int(r['n']),float(r['beta'])) for r in rows}):
        a=[r for r in rows if (int(r['n']),float(r['beta']))==key]
        assert len(a)==8
        e=np.array([[(float(r[k])-float(r['exact']))**2 for k in ['pt','cycle','graph']] for r in a])
        ix=np.vstack([np.arange(len(e)),rng.integers(len(e),size=(20000,len(e)))])
        z=np.sqrt(e[ix].mean(axis=1))
        gains[key]=z[:,[0]]/z[:,1:]
with (p/'contrasts_v32.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['reference_N','reference_beta','target_N','target_beta','mode','target_gain_over_reference_gain','low95','high95'])
    for a,b in [((4,.5),(9,.5)),((9,.3),(9,.5))]:
        ratio=gains[b]/gains[a]
        for j,k in enumerate(['cycle','graph']):
            line=[*a,*b,k,ratio[0,j],*np.quantile(ratio[1:,j],[.025,.975])]
            print(*line)
            writer.writerow(line)
