"""usage: analyze.py RAW_DIR OUT_DIR. Every run enters; see PROTOCOL.md."""
import numpy as np,sys,csv
from functools import reduce
R,O=sys.argv[1:3];cases=[('mixed2',2,0.),('mixed3',3,0.),('mixed4',4,0.),('flux',3,.48)];F=['0','0.05','0.1','0.25','0.5','1'];Fi=F
dims=[2,3,2,3];cuts=[(1,),(1,3),(0,2),(0,1,3),(0,1,2,3)];rng=np.random.default_rng(1)
def exact(al,phi):
    op=lambda f:reduce(np.kron,[f.get(i,np.eye(d)) for i,d in enumerate(dims)])
    X=np.array([[0,1.],[1,0]]);Z=[np.diag(np.linspace(1,-1,d)) for d in dims];T=np.roll(np.eye(3),1,0);Q=T*np.exp(1j*phi)+T.T*np.exp(-1j*phi)
    K=.35*sum(op({i:Z[i],(i+1)%4:Z[(i+1)%4]}) for i in range(4))+.2*op({0:Z[0]})-.17*op({3:Z[3]})+.45*(op({0:X})+op({2:X}))+.4*(op({1:Q})+op({3:Q}))+.22*op({0:X,1:T+T.T,2:X,3:np.diag([1.,0,0])})
    E,U=np.linalg.eigh(K);w=np.exp(.75*(E-E.max()));w/=w.sum();rho=(U*w)@U.conj().T;s=[]
    for c in cuts:
        r=[i for i in range(4) if i not in c];t=rho.reshape(dims*2).transpose([*c,*r,*[4+i for i in c],*[4+i for i in r]]);a=int(np.prod([dims[i] for i in c]));b=36//a
        s.append(np.log((np.linalg.eigvalsh(np.einsum('ikjk->ij',t.reshape(a,b,a,b)))**al).sum())/(1-al))
    return np.array(s)
def load(p):
    B={};cost={}
    for l in open(p).read().splitlines()[1:]:
        s,r=l.split(',',1)
        if r[0]=='#':cost[s]=[float(x) for x in r.split(',')[1:]]
        else:B.setdefault(s,[]).append([float(x) for x in r.split(',')])
    k=sorted(B);return k,np.array([B[s] for s in k]),np.array([cost[s] for s in k])
def longest(t):
    L=0
    for row in t:
        c=0
        for v in row:c=c+1 if v else 0;L=max(L,c)
    return L
def wilson(k,n,z=1.96):
    p=k/n;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/d;return max(0,c-h),min(1,c+h)
summ=[];runs=[]
for c,al,phi in cases:
    ref=exact(al,phi);A={};bias=2*0
    for f in F:
        k,B,cost=load(f'{R}/main_{c}_f{f}.csv');m=B.mean(1);re=m[:,10::2];lv=np.array([np.log(np.prod([dims[i] for i in s])) for s in cuts])
        # log bias = (alpha-1) ln d_A
        S=lv+np.log(re[:,:1]/re[:,1:])/(al-1);fr=B[:,:,5]<.05;st=B[:,:,8]>.9;N=B.shape[1]*1024
        A[f]=(S,cost,fr,st,B)
        for i,s in enumerate(k):runs.append([c,f,s,*S[i].round(6),fr[i].sum(),longest(fr[i:i+1]),st[i].sum(),longest(st[i:i+1]),B[i,:,5].mean().round(5),B[i,:,8].mean().round(5),cost[i,2],cost[i,0]])
    n=len(A['0'][0]);boot=rng.integers(n,size=(4000,n))
    def vt(f,ix):
        S,co=A[f][:2];return S[ix].var(axis=1,ddof=1)*co[:,2][ix].mean(1)[:,None],S[ix].var(axis=1,ddof=1)*co[:,0][ix].mean(1)[:,None]
    I=np.arange(n)[None]
    b2=rng.integers(n,size=(4000,n));base,b1=vt('0',boot),vt('1',b2)
    print(f'\n== {c} alpha {al} phi {phi} exact S13 {ref[1]:.5f}')
    for f in F:
        S,co,fr,st,B=A[f];o=B[:,:,8].mean(1);p=o.mean();tau=B.shape[1]*1024*o.var(ddof=1)/(2*p*(1-p));om=o[boot];pb=om.mean(1);tb=B.shape[1]*1024*om.var(axis=1,ddof=1)/(2*pb*(1-pb))
        d=S.mean(0)-ref;se=S.std(0,ddof=1)/np.sqrt(n);v=vt(f,I);w=vt(f,rng.integers(n,size=(4000,n)) if f!='0' else boot)
        r0=v[0][0]/vt('0',I)[0][0];r1=v[0][0]/vt('1',I)[0][0];g=lambda x:np.exp(np.log(x).mean(-1))
        q=lambda x:np.quantile(x,[.025,.975]);R0=w[0]/base[0];R1=w[0]/b1[0]
        ins=(v[1][0]/vt('0',I)[1][0])[1]
        row=dict(case=c,f=f,runs=n,frozen_runs=int(fr.any(1).sum()),frozen_lo=wilson(fr.any(1).sum(),n)[0],frozen_hi=wilson(fr.any(1).sum(),n)[1],frozen_blocks=int(fr.sum()),longest_frozen=longest(fr),stuck_runs=int(st.any(1).sum()),stuck_blocks=int(st.sum()),longest_stuck=longest(st),change=B[:,:,5].mean(),change_pair=np.nan if f=='1' else B[:,:,6].mean(),odd=p,tau=tau,tau_lo=q(tb)[0],tau_hi=q(tb)[1],dev=d[1],se=se[1],rmse=np.sqrt(((S[:,1]-ref[1])**2).mean()),worst=S[:,1][np.argmax(abs(S[:,1]-ref[1]))]-ref[1],max_z_all5=np.abs(d/se).max(),cpu=co[:,2].mean(),
          rel0=r0[1],rel0_lo=q(R0[:,1])[0],rel0_hi=q(R0[:,1])[1],rel0_instr=ins,rel1=r1[1],rel1_lo=q(R1[:,1])[0],rel1_hi=q(R1[:,1])[1],gm0=g(r0),gm0_lo=q(g(R0))[0],gm0_hi=q(g(R0))[1],gm1=g(r1),gm1_lo=q(g(R1))[0],gm1_hi=q(g(R1))[1],acc_word=B[:,:,3].mean(),z13=d[1]/se[1])
        summ.append(row)
        print('f %-4s frozen %3d/%d [%.3f,%.3f] blk %4d long %3d | stuck %3d blk %4d long %3d | chg %.3f odd %.4f tau %7.0f [%.0f,%.0f] | dev %+.4f(%.4f) rmse %.4f worst %+.3f maxz5 %.1f | cpu %.2f | VT/f0 %.3f [%.3f,%.3f] instr %.3f gm %.3f [%.3f,%.3f] | VT/f1 %.2f [%.2f,%.2f] gm %.2f [%.2f,%.2f]'%(f,row['frozen_runs'],n,row['frozen_lo'],row['frozen_hi'],row['frozen_blocks'],row['longest_frozen'],row['stuck_runs'],row['stuck_blocks'],row['longest_stuck'],row['change'],p,tau,*q(tb),d[1],se[1],row['rmse'],row['worst'],row['max_z_all5'],row['cpu'],r0[1],*q(R0[:,1]),ins,g(r0),*q(g(R0)),r1[1],*q(R1[:,1]),g(r1),*q(g(R1))))
print('\n== known bad case, exact',exact(3,.48)[1])
bad=[]
for f in F:
    k,B,co=load(f'{R}/bad_flux_f{f}.csv');m=B[0].mean(0);S=np.log(9)+np.log(m[10]/m[14])/2 if 0 else np.log(9)+np.log(m[10]/m[10+4])/2
    e=np.genfromtxt(f'{R}/escape_flux_f{f}.csv',delimiter=',',skip_header=1);t=e[:,2]
    b=t[rng.integers(len(t),size=(4000,len(t)))].mean(1)
    bad.append([f,S,int((B[0,:,5]<.05).sum()),int((B[0,:,8]>.9).sum()),int(e[:,1].sum()),len(t),np.median(t),t.mean(),*np.quantile(b,[.025,.975]),t.max(),int(e[:,3].sum())]);print('f %s S %.4f frozen blocks %d stuck %d | escape: started odd %d/%d median %.0f mean %.0f [%.0f,%.0f] max %.0f censored %d'%tuple(bad[-1]))
def dump(n,h,r):
    with open(f'{O}/{n}','w',newline='') as g:w=csv.writer(g);w.writerow(h);w.writerows(r)
dump('summary.csv',summ[0].keys(),[x.values() for x in summ])
dump('runs.csv','case f seed S_1 S_13 S_02 S_013 S_0123 frozen_blocks longest_frozen stuck_blocks longest_stuck change_rate odd_fraction cpu_s instructions'.split(),runs)
dump('bad_case.csv','f S_13_seed900301 frozen_blocks stuck_blocks started_odd n median_steps mean_steps mean_lo mean_hi max_steps censored'.split(),bad)
