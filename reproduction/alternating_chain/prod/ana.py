import json,sys,glob,numpy as np
from prod import load,entropy
def result(tag):
    m=json.load(open(tag+'.json'));eta=np.array(m['log_eta']);N,a=m['N'],m['alpha'];n=len(eta)
    X=np.array([load(f,n)[0].mean(0) for f in sorted(glob.glob(tag+'_[0-9][0-9].csv'))]);R=len(X)
    def est(M):
        s=entropy(M,eta,a);pre=s[:N]
        if n==N+1:return pre
        suf=np.append(s[N:],s[N-1]);return np.concatenate([pre,suf,[pre[k-1]+suf[N-k-1]-pre[N-1] for k in range(1,N)]])
    f=est(X.sum(0));j=np.array([est(X.sum(0)-x) for x in X]);return m,f,np.sqrt((R-1)/R*((j-j.mean(0))**2).sum(0)),X
def reference(N,beta,a,n):
    r=[json.load(open(f)) for f in glob.glob(f'../ref_{N}_{beta}_*.json')];r=[d for d in r if f'pre{a}' in d]
    if not r:return None
    d=max(r,key=lambda d:(d['chi'],d['steps']));p,s=np.array(d[f'pre{a}']),np.array(d[f'suf{a}'])
    return p if n==N else np.concatenate([p,s,[p[k-1]+s[N-k-1]-p[-1] for k in range(1,N)]])
if __name__=='__main__':
    for t in sorted(glob.glob('mix_*.json')):
        t=t[:-5];m,f,se,X=result(t);N=m['N'];h=N//2-1;r=reference(N,m['beta'],m['alpha'],len(f))
        out=f'{t}: half {f[h]:.4f}({se[h]:.4f}) full {f[N-1]:.4f}({se[N-1]:.4f}) site {f[0]:.4f}({se[0]:.4f})'
        if len(f)>N:out+=f' I {f[2*N+h]:.4f}({se[2*N+h]:.4f})'
        if r is not None:
            z=(f-r)/se;out+=f' | ref {r[h]:.4f} {r[N-1]:.4f}'+(f' {r[2*N+h]:.4f}' if len(f)>N else '')+f' | rms z {np.sqrt((z**2).mean()):.2f} max {abs(z).max():.2f}'
        d=load(t+'_00.csv',len(X[0]))[1];print(out,'acc,q',d[:,1:3].mean(0).round(2))
