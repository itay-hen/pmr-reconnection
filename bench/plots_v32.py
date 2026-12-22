"""Log-scale RMSE, masks and equal-time ratios. One marker per cell and method."""
import sys,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
from build import SIZES,bonds
root,folder=map(Path,sys.argv[1:3])
folder.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.,'mathtext.fontset':'dejavusans',
 'axes.linewidth':.6,'axes.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#5b666f','xtick.major.size':2.5,'ytick.major.size':2.5,
 'xtick.major.width':.6,'ytick.major.width':.6,'axes.axisbelow':True,
 'pdf.fonttype':42,'legend.frameon':False,'legend.fontsize':7.7,'legend.handletextpad':.3})
ink='#172b3b';teal='#007566';blue='#2855a5';rust='#b34619';gray='#667384'
styles={'pt':(rust,'^','PT + MBAR'),'word':(gray,'D','PMR, basic'),'cycle':(blue,'s','PMR, cycles'),'graph':(teal,'o','PMR, graph')}
def read(name):
    with (root/name/'summary.csv').open() as f:
        return {(int(d['n']),float(d['beta'])):{k:float(v) for k,v in d.items()} for d in csv.DictReader(f)}
def key(k):
    c,m,s=styles[k]
    return Line2D([],[],marker=m,ms=4.5,mew=1.,color=c,mfc='white',lw=0,label=s)
def grid(ax):
    ax.set_yscale('log');ax.grid(axis='y',color='#c3d1d8',lw=.5);ax.yaxis.set_minor_locator(NullLocator())
def draw(ax,rows,k,x,delta=0.,metric='rmse'):
    color,m,label=styles[k]
    y=lambda t:np.array([d[k+'_'+t] for d in rows])
    v=y(metric)
    lo,hi=('lo','hi') if metric=='rmse' else ('gainlo','gainhi')
    ax.errorbar(x+delta,v,yerr=[v-y(lo),y(hi)-v],color=color,mfc='white',marker=m,lw=0,ms=4,
                elinewidth=.95,capsize=1.7,mew=.93)
def lattice(ax,n):
    w,A=SIZES[n]
    def xy(i):return (i%w,-(i//w))
    p=ax.inset_axes([.58,1.022,.36,.225]);p.set_aspect('equal');p.axis('off')
    p.set_xlim(-.48,w-.52);p.set_ylim(-n//w+.52,.48)
    for i,j in bonds(n):p.plot(*zip(xy(i),xy(j)),color='#718695',lw=.95,zorder=1)
    for i in range(n):
        p.scatter(*xy(i),s=25,edgecolor=ink,color=ink if i in A else 'white',lw=.9,zorder=2)
def save(fig,name):
    fig.savefig(folder/(name+'_v32.pdf'),metadata={'CreationDate':None});plt.close(fig)
def short():
    data=read('short')
    fig,axs=plt.subplots(1,3,figsize=(7.0,3.54),sharey=True)
    fig.subplots_adjust(left=.092,right=.986,bottom=.192,top=.714,wspace=.14)
    for j,n in enumerate([4,6,9]):
        ax=axs[j]
        rows=[data[n,b] for b in (.3,.5,1.)]
        grid(ax);lattice(ax,n)
        ax.text(.02,1.148,'(%s)   $N=%d$'%('abc'[j],n),transform=ax.transAxes,ha='left',va='center',fontsize=9,color=ink)
        ax.text(.02,1.045,'$|A|=%d$'%(n//2),transform=ax.transAxes,ha='left',va='center',color=gray)
        for k,d in zip(styles,(-.253,-.084,.084,.253)):draw(ax,rows,k,np.arange(3),d)
        ax.set_xlim(-.46,2.46);ax.set_ylim(7.e-4,6.)
        ax.set_xticks(range(3),['0.3','0.5','1.0'])
        for i,d in enumerate(rows):
            ax.text(i,-.227,f"{d['seconds']:.2f}",color=gray,ha='center',va='center',transform=ax.get_xaxis_transform(),fontsize=7.4)
        if j==0:
            ax.set_ylabel(r'RMSE of $S_2$  (nats)')
            ax.text(-.1,-.090,r'$\beta$',ha='right',va='center',transform=ax.transAxes)
            ax.text(-.1,-.227,r'$t$ (s)',ha='right',va='center',transform=ax.transAxes,color=gray)
    fig.legend(handles=[key(k) for k in styles],ncol=4,loc='upper center',bbox_to_anchor=(.54,.99),columnspacing=1.7)
    save(fig,'timing')
def full():
    data=read('long')|read('control')
    names=[(4,.5),(6,.5),(9,.5),(9,.3)]
    rows=[data[k] for k in names]
    fig,ax=plt.subplots(figsize=(3.38,2.83))
    fig.subplots_adjust(left=.18,right=.96,bottom=.245,top=.84)
    grid(ax);x=np.array([0,1.,2.,3.22])
    ax.axvline(2.61,ls='--',color='#82949c',lw=.65)
    for k,d in zip(['cycle','graph'],[-.11,.11]):draw(ax,rows,k,x,d,'gain')
    ax.set_xlim(-.46,3.68);ax.set_ylim(.8,max(2200,1.5*max(z["graph_gainhi"] for z in rows)))
    ax.set_yticks([1,10,100,1000],['1','10','100','1000'])
    ax.set_ylabel('PT RMSE / direct RMSE')
    ax.set_xticks(x,[str(n) for n,b in names])
    for i,label in enumerate(['$N$',r'$\beta$',r'$t$ (s)']):
        ax.text(-.07,-.113-i*.13,label,ha='right',va='center',transform=ax.transAxes,color=ink if i<2 else gray,fontsize=7.6)
    for i,(n,b) in enumerate(names):
        ax.text(x[i],-.243,str(b),transform=ax.get_xaxis_transform(),ha='center',va='center',fontsize=7.7)
        ax.text(x[i],-.373,f"{rows[i]['seconds']:.0f}",transform=ax.get_xaxis_transform(),color=gray,ha='center',va='center',fontsize=7.6)
    fig.legend(handles=[key('cycle'),key('graph')],ncol=2,loc='upper center',bbox_to_anchor=(.555,.995),columnspacing=1.1)
    save(fig,'gain')
short()
if (root/'long'/'summary.csv').exists():full()
