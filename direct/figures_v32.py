"""Rebuild all version 32 plots and the paired column contrast."""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root,folder=map(Path,sys.argv[1:3])
folder.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.,'mathtext.fontset':'dejavusans',
 'axes.linewidth':.6,'axes.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#5b666f','xtick.major.size':2.5,'ytick.major.size':2.5,
 'xtick.major.width':.6,'ytick.major.width':.6,'axes.axisbelow':True,
 'pdf.fonttype':42,'legend.frameon':False,'legend.fontsize':7.4,'legend.handletextpad':.35})
ink='#172b3b';teal='#007566';blue='#2855a5';orange='#ba4a12';purple='#7c448e'
def data(group,name,mode=None):
    with open(root/group/'summary.csv') as f:
        return [x for x in csv.DictReader(f) if x['case']==name and int(x['k']) and (not mode or x['mode']==mode)]
def v(r,k):return np.array([float(row[k]) for row in r])
def bars(ax,x,y,err,color,marker,label,ms=3.4):
    ax.errorbar(x,y,yerr=err,fmt=marker,color=color,elinewidth=.75,mfc='white',mew=.8,
                capsize=1.4,ms=ms,label=label)
def pair(top=.97,ratio=1.25):
    fig,(ax,ay)=plt.subplots(2,1,figsize=(3.37,3.42),sharex=True,gridspec_kw={'height_ratios':[ratio,1]})
    fig.subplots_adjust(left=.172,right=.974,bottom=.128,top=top,hspace=.115)
    return fig,ax,ay
def finish(fig,name):
    for i,ax in enumerate(fig.axes):
        ax.grid(axis='y',color='#d6dfe2',lw=.45)
        ax.text(.98 if name=='chain' else .018,.965,'('+chr(97+i)+')',va='top',
                ha='right' if name=='chain' else 'left',transform=ax.transAxes,fontsize=8.5,color=ink)
    fig.axes[1].axhline(0,c=ink,lw=.65)
    if name!='mixed':
        fig.axes[1].set_xlim(.2,32.8)
        fig.axes[1].set_xticks([1,8,16,24,32]);fig.axes[1].set_xlabel('Number of sites in $A$')
    fig.savefig(folder/(name+'_v32.pdf'),metadata={'CreationDate':None})
    plt.close(fig)
fig,ax,ay=pair(.89,1.18)
x=np.arange(5)
for j,(name,col,m,l) in enumerate([('mixed2',teal,'o',r'$\alpha=2$'),('mixed3',blue,'s',r'$3$'),('mixed4',orange,'^',r'$4$'),('flux',purple,'D',r'$3,\ \phi=0.48$')]):
    r=data('words',name)
    xx=x+(j-1.5)*.162
    bars(ax,xx,v(r,'S'),v(r,'SE'),col,m,l)
    bars(ay,xx,1e3*(v(r,'S')-v(r,'reference')),1e3*v(r,'SE'),col,m,l)
ax.set_ylim(.5,3.2);ax.set_ylabel(r'$S_\alpha(A)$')
ax.legend(loc='lower center',bbox_to_anchor=(.5,1.008),ncol=4,columnspacing=.7,borderaxespad=0)
ay.set_ylim(-21,19);ay.set_yticks([-15,-5,5,15])
ay.set_ylabel(r'$10^3(S_\alpha-S_\alpha^{\rm ED})$')
ay.set_xticks(x,['1','1,3','0,2','0,1,3','0,1,2,3']);ay.set_xlim(-.52,4.47)
ay.set_xlabel('Sites in $A$');finish(fig,'mixed')
fig,ax,ay=pair()
for a,col,m in [(2,teal,'o'),(3,orange,'s')]:
    r=data('long','open'+str(a));x=v(r,'k')
    y=np.exp((1-a)*v(r,'S'));e=(a-1)*v(r,'SE')*y
    ax.plot(x,np.exp((1-a)*v(r,'reference')),lw=.85,color=col)
    sl=slice(1,None,2)
    bars(ax,x[sl],y[sl],e[sl],col,m,rf'$\alpha={a}$',3.05)
    bars(ay,x+(a-2.5)*.34,1000*(v(r,'S')-v(r,'reference')),1000*v(r,'SE'),col,m,'',2.5)
ax.set_yscale('log');ax.set_yticks(10.**np.arange(-6,1,2));ax.set_ylim(8e-7,3)
ax.legend(loc='lower left',handlelength=1.1);ax.set_ylabel(r'$\mathrm{Tr}\,\rho_A^\alpha$')
ay.set_ylim(-9,9);ay.set_ylabel(r'$10^3(S_\alpha-S_\alpha^{\rm ref})$')
finish(fig,'chain')
fig,ax,ay=pair(ratio=1.45)
results=[]
for mode,c,m,txt in [('weighted',blue,'o','PMR'),('exact',orange,'s','Conditional')]:
    r=data('pmrgraph','square',mode);x=v(r,'k');s=v(r,'S');e=v(r,'SE')
    ax.plot(x,s,color=c,lw=.6,alpha=.68)
    bars(ax,x,s,e,c,m,txt,2.9)
    results.append((s,e))
    X=np.stack([np.loadtxt(root/'pmrgraph'/f'square_{mode}_{i:02}.csv',delimiter=',',skiprows=1) for i in range(12)])
    P=X[:,:,38:].mean(1)
    def diff(v):return .115*8-np.log(v[...,16]/v[...,8])
    print(mode,'S(16) - S(8)',diff(P.sum(0)),diff(P.sum(0)-P).std()*np.sqrt(11))
(s0,e0),(s1,e1)=results
bars(ay,x,1000*(s0-s1),1000*np.hypot(e0,e1),teal,'o','',2.7)
for a in [ax,ay]:
    for x in [8,16,24,32]:a.axvline(x,lw=.45,ls='--',c='#728793',zorder=0)
ax.set_ylim(.57,2.84);ax.set_ylabel(r'$S_2(A)$');ax.legend(loc='lower right',ncol=2,handlelength=1.2,columnspacing=.7)
ay.set_ylim(-39,36);ay.set_ylabel(r'$10^3\,\Delta S_2$')
finish(fig,'square')
