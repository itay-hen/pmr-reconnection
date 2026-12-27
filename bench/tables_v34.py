"""Compare two resolutions of identical PMR tables with the same executable."""
import argparse, csv, math, sys, time
import subprocess as sp
from pathlib import Path
import numpy as np
from build import inputs
from evaluate import exact
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'direct'/'words'))
from examples import prepare
from analyze import reference

cases=['flux','chain','square']
runs=24
warm,blocks,steps=4096,64,512
modes=['pairs','auto']

def chain():
    rows=['6 2 1.0 11 4','2 2 2 2 2 2']
    rows.extend(f'2 -1 {i} {i+1} 0 0 1 0 -1 0 -1 0 1 0' for i in range(5))
    rows.extend(f'1 {i} {i} 1 1 0 1 0' for i in range(6))
    for k in range(4):rows.append(' '.join(map(str,[.35*k,k,*range(k)])))
    return '\n'.join(rows)+'\n'

def tables():
    return dict(flux=prepare('flux'),chain=chain(),square=inputs(9,.5))

def truth():
    # Dense 6-spin open chain in the Z basis. Trace out the last three sites.
    i=np.arange(64);K=np.zeros((64,64))
    for j in range(6):
        K[i,i^(1<<j)]+=1.
        if j:K[i,i]+=1.-2.*(((i>>j)^(i>>(j-1)))&1)
    e,v=np.linalg.eigh(K)
    w=np.exp(e-e.max());rho=(v*(w/w.sum()))@v.T
    r=np.einsum('abcb->ac',rho.reshape(8,8,8,8))
    assert abs(np.trace(r)-1)<1.e-12
    return dict(flux=reference('flux')[2],chain=-np.log(np.trace(r@r)),square=exact(9,.5))

def run(folder,exe):
    folder.mkdir(exist_ok=False,parents=True)
    for key,value in tables().items():(folder/(key+'.txt')).write_text(value)
    with (folder/'manifest.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['case','i','seed','position','mode','seconds'])
        for i in range(runs):
            for j,c in enumerate(cases):
                seed=3414000+10000*j+103*i
                for pos,mode in enumerate(modes if (i+j)%2==0 else modes[::-1]):
                    dest=folder/f'{c}_{mode}_{i:02}.csv'
                    args=[exe,folder/(c+'.txt'),str(warm),str(blocks),str(steps),str(seed)]
                    if mode=='pairs':args.append('--pairs-only')
                    with dest.open('x') as out:
                        t=time.perf_counter()
                        sp.run(args,stdout=out,check=True)
                        wall=time.perf_counter()-t
                    w.writerow([c,i,seed,pos,mode,wall]);f.flush()
            print(i+1,'of',runs,'matched sets complete',flush=True)

def save(path,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader();out.writerows(rows)

def summarize(folder):
    refs=truth()
    for name,data in tables().items():
        assert (folder/(name+'.txt')).read_text()==data
    with (folder/'manifest.csv').open() as f: manifest=list(csv.DictReader(f))
    assert len(manifest)==len(cases)*len(modes)*runs
    records=[];stats=[]
    for j,c in enumerate(cases):
        a,k,eta=[(3,2,2.*np.log(9.)),(2,3,.35*3),(2,4,.35*4)][j]
        draws=np.random.default_rng(3414900+j).integers(0,runs,(20000,runs))
        for mode in modes:
            data=[]
            for i in range(runs):
                [meta]=[r for r in manifest if r['case']==c and r['mode']==mode and int(r['i'])==i]
                assert int(meta['seed'])==3414000+10000*j+103*i
                assert int(meta['position'])==(modes.index(mode)+(i+j))%2
                x=np.genfromtxt(folder/f'{c}_{mode}_{i:02}.csv',delimiter=',',names=True)
                assert len(x)==blocks and (x['block']==np.arange(blocks)).all()
                cols=[name for name in x.dtype.names if name.startswith('p')]
                np.testing.assert_allclose(sum(x[n] for n in cols),x['omega'],rtol=1e-10,atol=1e-13)
                if c!='flux':
                    for p in cols:np.testing.assert_allclose(x[p],x['re'+p[1:]],atol=1e-13,rtol=0)
                den,num=x['re0'].mean(),x['re'+str(k)].mean()
                if not (den>0 and num>0):raise ValueError('Unresolved ratio for '+str(meta))
                S=(eta-np.log(num/den))/(a-1.)
                rec=dict(**meta,S=S,reference=refs[c],error=S-refs[c],omega=x['omega'].mean(),
                         word=x['word'].mean(),seam=x['seam'].mean(),both=x['both'].mean(),accept=x['accept'].mean())
                data.append(rec);records.append(rec)
            def z(name):return np.array([float(r[name]) for r in data])
            sq=z('error')**2
            rmse=math.sqrt(sq.mean())
            boot=np.sqrt(sq[draws].mean(1))
            if mode=='pairs':base=rmse;baseboot=boot
            gain=base/float(rmse);ratio=baseboot/boot
            lo,hi=np.quantile(boot,[.025,.975]);glo,ghi=np.quantile(ratio,[.025,.975])
            row=dict(case=c,mode=mode,alpha=a,k=k,runs=runs,warm=warm,retained=blocks*steps,
                     reference=refs[c],mean=z('S').mean(),bias=z('error').mean(),rmse=rmse,
                     lo95=lo,hi95=hi,pair_over_mode=gain,ratio_lo95=glo,ratio_hi95=ghi,
                     seconds_median=np.median(z('seconds')),mean_weight=z('omega').mean(),
                     accept=z('accept').mean(),seam=z('seam').mean(),word=z('word').mean(),
                     both=z('both').mean(),both_SE=z('both').std(ddof=1)/np.sqrt(runs))
            stats.append(row);print(c,mode,*[f'{n}={row[n]:.6g}' for n in ['rmse','pair_over_mode','ratio_lo95','ratio_hi95','seconds_median','both']])
    save(folder/'estimates.csv',records)
    save(folder/'summary.csv',stats)
    return stats

def plot(stats,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.8,'mathtext.fontset':'dejavusans',
        'axes.linewidth':.6,'axes.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#5b666f','xtick.major.size':2.5,'ytick.major.size':2.5,'axes.axisbelow':True,
        'pdf.fonttype':42,'legend.frameon':False,'legend.fontsize':7.6,'legend.handletextpad':.4})
    fig,(ax,bx)=plt.subplots(2,1,figsize=(3.38,3.13),sharex=True,gridspec_kw={'height_ratios':[1.35,1]})
    fig.subplots_adjust(left=.19,right=.97,bottom=.14,top=.84,hspace=.19)
    for axis,title in [(ax,'(a)'),(bx,'(b)')]:
        axis.grid(axis='y',color='#c9d6df',lw=.55)
        axis.text(.02,.92,title,ha='left',va='top',color='#203b4d',transform=axis.transAxes)
        axis.set_xlim(-.63,2.52)
    ax.set_yscale('log');ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel('RMSE (nats)')
    bx.set_ylabel('Both change (%)')
    bx.set_xticks(range(3),['Mixed','Ising','Heisenberg'])
    handles=[]
    for k,(color,marker,label) in enumerate([('#2855a5','s','Pairs only'),('#007566','o','Automatic')]):
        rows=stats[k::2]
        v=lambda name:np.array([r[name] for r in rows])
        x=np.arange(3)+(.1 if k else -.1)
        y=v('rmse')
        for axis,values,error in [(ax,y,[y-v('lo95'),v('hi95')-y]),(bx,100*v('both'),100*v('both_SE'))]:
            axis.errorbar(x,values,yerr=error,lw=0,elinewidth=.95,capsize=1.9,
                           marker=marker,mfc='white',ms=4,markeredgewidth=.95,color=color)
        handles.append(Line2D([],[],marker=marker,ms=4,mfc='white',color=color,lw=0,label=label))
    ax.margins(y=.12)
    bx.set_ylim(0,max(x['both']+x['both_SE'] for x in stats)*117)
    fig.legend(handles=handles,loc='upper center',ncol=2,columnspacing=1.45,bbox_to_anchor=(.555,1.0))
    out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/'tables_v34.pdf',metadata={'CreationDate':None})
    plt.close(fig)

def check(build):
    """Test which tables pass recognition and check both modes on the same input."""
    import tempfile, io
    refs=truth()
    # Independent Ising check using singular values of an open-chain correlator.
    u,d,v=np.linalg.svd(np.eye(6)-np.eye(6,k=-1))
    sv=np.linalg.svd(((u*np.tanh(d))@v)[:3,:3],compute_uv=False)
    assert abs(-np.log((1+sv**2)/2).sum()-refs['chain'])<1e-10
    with tempfile.TemporaryDirectory() as directory:
        for c,nflat,total in [('flux',1,9),('chain',11,11),('square',12,12)]:
            path=Path(directory)/(c+'.txt')
            path.write_text(tables()[c])
            raw=sp.check_output([build/'paired_graph_test','--count',path],text=True)
            assert tuple(map(int,raw.split()))==(nflat,total)
            for flags in [[],['--pairs-only']]:
                out=sp.check_output([build/'collective',path,'128','4','256','3400301',*flags],text=True)
                a=np.genfromtxt(io.StringIO(out),delimiter=',',names=True)
                assert len(a)==4 and np.isfinite(a['omega']).all()
                np.testing.assert_allclose(sum(a[k] for k in a.dtype.names if k.startswith('p')),a['omega'])
                for key in ['word','seam','both','accept']:
                    assert (a[key]>=0).all() and (a[key]<=1).all()
                assert (a['both']<=np.minimum(a['seam'],a['word'])).all()
            print(c,nflat,'of',total,'whole tables, two sampling modes verified.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path,nargs='?')
    p.add_argument('--check',type=Path,help='Check the executables in this build directory')
    p.add_argument('--exe',type=Path,help='Run fresh trials in an unused folder')
    p.add_argument('--figures',type=Path)
    args=p.parse_args()
    if args.check:
        check(args.check.resolve());sys.exit(0)
    if args.results is None:p.error("supply a results folder")
    if args.exe:run(args.results,args.exe.resolve())
    summary=summarize(args.results)
    if args.figures:plot(summary,args.figures)
