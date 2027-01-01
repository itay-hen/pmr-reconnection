"""analysis.py writes build/results.csv and build/ladder.csv from the runs in data"""
import csv,json,sys
from pathlib import Path
import numpy as np
code=Path(__file__).resolve().parent;out=code/'build';out.mkdir(exist_ok=True)
import models as M
from cases_paper import paper
data=code/'data';rows=[];summary=[]
def load(c,k):
    R=[json.loads(l) for l in open(data/f'{c}.jsonl')];R=[r for r in R if r['subsystem']==k];R.sort(key=lambda r:r['seed']);return R
def lng(R):
    """ln G_A on the ladder: delete-one estimates"""
    x=np.array([r['lnG'] for r in R]);p=np.array([r['re'] for r in R]);n=len(R);i=np.arange(n)
    f=lambda s:x[s].mean(0)+np.log(p[s].mean(0))
    return f(i>=0),np.array([f(i!=j) for j in i])
def combine(parts,alpha):
    """sum of c ln G over independent ladders, divided by 1-alpha"""
    v=sum(c*a for c,(a,_) in parts)/(1-alpha)
    e=np.sqrt(sum(c*c*(len(J)-1)*J.var(0) for c,(_,J) in parts))/(alpha-1);return v,e
def reference(c,d,t,a,cuts,beta):
    if c.startswith(('ring','eight')):
        e=M.exact(d,t,cuts,a,beta);return (e-e[:,:1])/(1-a)
    if c.startswith('ising'):
        return np.array([np.r_[0,[M.free_ising(len(d),1.,b,a)[len(A)-1] for A in cuts[1:]]] for b in beta])
def zref(c,d,t,a,B):
    if c.startswith(('ring','eight')):return M.exact(d,t,[()],a,B)[:,0]
    if c.startswith('ising'):
        n=len(d);m=np.zeros((2*n,2*n))
        for i in range(n):m[2*i,2*i+1]=2
        for i in range(n-1):m[2*i+1,2*i+2]=2
        e=np.linalg.eigvalsh(1j*(m-m.T));e=e[e>0];return np.array([a*np.log(2*np.cosh(b*e/2)).sum() for b in B])
    if c.startswith('alt'):
        from scipy.interpolate import CubicSpline
        T=np.array(json.load(open(data/f'tnlnz_{len(d)}.json')));return a*CubicSpline(np.r_[0,T[:,0]],np.r_[np.log(d).sum(),T[:,1]],bc_type=((1,0.),'not-a-knot'))(B)
    E=json.load(open(data/'square_exact.json'))['rows'];return np.array([a*min(E,key=lambda r:abs(r['beta']-b))['lnZ'] for b in B])
if __name__=='__main__':
    from scipy.interpolate import CubicSpline
    for c,((d,t),a,b,cuts,*_) in paper.items():
        if not (data/f'{c}.jsonl').exists():continue
        R=[load(c,k) for k in range(len(cuts))]
        if min(map(len,R))<2:print('skip',c,list(map(len,R)));continue
        G=[lng(r) for r in R];B=np.array(R[0][0]['beta']);ref=reference(c,d,t,a,cuts,B)
        Q=[(('S',A),[(1,G[k]),(-1,G[0])]) for k,A in enumerate(cuts) if k]
        if c.startswith('alt16'):Q.append((('I',cuts[1]),[(1,G[1]),(1,G[2]),(-1,G[3]),(-1,G[0])]))
        tn=None
        if c.startswith('alt'):
            T=json.load(open(data/f'tn_{len(d)}_40.json'));tb=np.array([0]+[x['beta'] for x in T])
            def tnet(A):
                n=len(d);left=A[0]==0;k=len(A)
                hot=sum(np.log(d[i]) for i in A);y=np.array([hot]+[x[f"{'pre' if left else 'suf'}{a}"][k-1] for x in T])
                return tb,y
        for (kind,A),parts in Q:
            v,e=combine(parts,a)
            if ref is not None:x=ref[:,cuts.index(A)]
            elif c.startswith('alt'):
                f=lambda A:CubicSpline(*tnet(A),bc_type=((1,0.),'not-a-knot'))(B)
                x=f(A) if kind=='S' else f(cuts[1])+f(cuts[2])-f(cuts[3])
            else:
                E=json.load(open(data/'square_exact.json'));i=[tuple(s) for s in E['subsystems']].index(A)
                x=np.array([min(E['rows'],key=lambda r:abs(r['beta']-b))[str(a)][i] for b in B]);assert all(min(abs(r['beta']-b) for r in E['rows'])<1e-9 for b in B)
            z=(v-x)/e
            if kind=='S' and A==cuts[1]:
                v0,J=G[0];e0=np.sqrt((len(J)-1)*J.var(0));y=zref(c,d,t,a,B)
                if y is not None:print('ln Z check',c,'target',round(v0[-1],3),round(e0[-1],3),round(y[-1],3),'z',round((v0-y)[-1]/e0[-1],2),'max z',round(abs((v0-y)/e0).max(),2))
            for j in range(len(B)):rows.append([c,a,kind,' '.join(map(str,A)),j+1,B[j],v[j],e[j],x[j]])
            summary.append([c,kind,A,len(R[0]),len(B),round(v[-1],4),round(e[-1],4),round(x[-1],4),round(z[-1],2),round(abs(z).max(),2),round(float(np.sqrt((z**2).mean())),2)])
    with open(out/'results.csv','w',newline='') as f:w=csv.writer(f);w.writerow('case alpha kind subsystem j beta value error reference'.split());w.writerows(rows)
    with open(out/'ladder.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('case alpha j K x beta swap accept length phase'.split())
        for c,((d,t),al,b,cuts,*_) in paper.items():
            if not (data/f'{c}.jsonl').exists():continue
            R=load(c,len(cuts)-1 if not c.startswith('alt16') else 1);R=R or load(c,0);K=R[0]['K']
            m=lambda k:np.mean([r[k] for r in R],0)
            s,ac,le,p=m('swap'),m('accept'),m('length'),m('re')
            for j in range(K):w.writerow([c,al,j+1,K,(j+1)/K,R[0]['beta'][j],s[j] if j<K-1 else -1,ac[j],le[j],p[j]])
    for s in summary:print(*s)
    for c in paper:
        if (data/f'{c}.jsonl').exists():
            R=[json.loads(l) for l in open(data/f'{c}.jsonl')];n=[len(load(c,k)) for k in range(len(paper[c][3]))]
            print(c,'runs',n,'K',R[0]['K'],'cpu %.1f'%np.mean([r['cpu'] for r in R]),'swap %.2f'%min(min(r['swap']) for r in R),'min accept %.2f'%min(min(r['accept']) for r in R),'trips min %d mean %.0f'%(min(r['trips'] for r in R),np.mean([r['trips'] for r in R])),'phase %.3f'%min(r['re'][-1] for r in R),'length %.1f'%max(r['length'][-1] for r in R))
