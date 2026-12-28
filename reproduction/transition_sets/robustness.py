"""Sensitivity to timing retries and the tail of the run distribution."""
from summarize import read,save,cases,cuts
from pathlib import Path
import sys,numpy as np
def check(series):
    truth={r['case']:r for r in read(Path('exact.csv'))}
    rows=[r for f in sorted(Path(series).glob('*.csv')) for r in read(f) if int(r['attempt'])==0]
    full=read(Path(series+'_runs.csv'))
    assert len(rows)==len(full)
    out=[]
    for cell in read(Path(series+'_allcuts.csv')):
        m,c,k=cell['method'],cell['case'],int(cell['cut'])
        a=cases[c][1];exact=float(truth[c]['S'+str(k)])
        d=np.prod([2+i%2 for i in cuts[k]])
        def extract(data,mode):
            subset=sorted([r for r in data if r['case']==c and r['method']==mode],key=lambda r:int(r['run']))
            assert len(subset)==int(cell['runs'])
            x=lambda col:np.array([float(r[col]) for r in subset])
            with np.errstate(invalid='ignore',divide='ignore'):
                err=np.log(d)-np.log(x('re'+str(k))/x('re0'))/(a-1)-exact
            return err,x('seconds')
        rmse=lambda e:np.sqrt(np.mean(e**2))
        ref=cell['baseline']
        first,wall=extract(rows,m);base,_=extract(rows,ref)
        kept,_=extract(full,m);word,_=extract(full,ref)
        np.testing.assert_allclose(float(cell['rmse']),rmse(kept),atol=1e-12)
        out.append(dict(case=c,method=m,cut=k,baseline=ref,subset=cell['subset'],first_rmse=rmse(first),
            first_gain=rmse(base)/rmse(first),first_wall_mean=wall.mean(),first_wall_max=wall.max(),
            retained_gain=rmse(word)/rmse(kept),retained_median_abs_error=np.median(abs(kept)),
            retained_max_abs_error=np.max(abs(kept)),retained_top_mse_share=np.max(kept**2)/np.sum(kept**2)))
    save(Path(series+'_robustness.csv'),out)
if __name__=='__main__':
    for s in sys.argv[1:] or ['primary','sensitivity','followup','repeat8','regroup','final8']:check(s)
