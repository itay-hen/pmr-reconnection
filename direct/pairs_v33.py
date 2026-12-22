"""Draw the ternary example and the mixed-system check from paired blocks."""
import csv,sys
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,FancyArrowPatch
from matplotlib.lines import Line2D
source,target=map(Path,sys.argv[1:3]);target.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.,'mathtext.fontset':'dejavusans',
 'axes.linewidth':.6,'axes.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#5b666f','xtick.major.size':2.5,'ytick.major.size':2.5,'axes.axisbelow':True,
 'pdf.fonttype':42,'legend.frameon':False,'legend.fontsize':7.4,'legend.handletextpad':.2})
ink='#172b3b';teal='#007566';blue='#2855a5';rust='#b34619';gray='#647586'
fig=plt.figure(figsize=(3.38,1.59))
ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,244),ylim=(0,115),aspect='equal');ax.axis('off')
def label(x,y,s,c=ink,sz=8,bold=False):
    ax.text(x,y,s,ha='center',va='center',fontsize=sz,color=c,weight='bold' if bold else 'normal')
def arrow(x,y,u,v,c,rad=0,start=6.6):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=7.3,lw=1.05,color=c,
                   connectionstyle=f'arc3,rad={rad}',shrinkA=start,shrinkB=start))
label(39,105,'(a)  Separate',bold=True);label(162,105,'(b)  Reconnected',bold=True)
for j,x in enumerate([40,121,202]):
    color=teal if j==2 else blue
    for i,y in enumerate([79,40]):
        a,b=(0,0) if j<2 else (1+i,2-i)
        arrow(x-20,y,x+20,y,color)
        for dx,v in [(-20,a),(20,b)]:
            ax.add_patch(Circle((x+dx,y),6.3,ec=color,fc='white',lw=.95,zorder=3))
            label(x+dx,y,str(v),ink,8)
        if j==0:arrow(x+20,y,x-20,y,color,-.66 if i==0 else .66)
    if j:
        arrow(x+20,79,x-20,40,color,.13);arrow(x+20,40,x-20,79,color,.13)
    label(x,19,'00' if j<2 else '11',color,8.2,True)
ax.plot([80,80],[1,113],lw=.6,color='#c7d4dc')
label(40,6,r'$p_\varnothing=1/3$');label(162,6,r'$p_A=2/3$')
fig.savefig(target/'pair_v33.pdf',metadata={'CreationDate':None});plt.close(fig)
with (source/'summary.csv').open() as f:rows=list(csv.DictReader(f))
fig,ax=plt.subplots(figsize=(3.38,1.98));fig.subplots_adjust(left=.178,right=.971,bottom=.236,top=.784)
ax.axhline(0,lw=.8,color=gray)
ax.grid(axis='y',color='#dee6eb',lw=.55)
labels=[r'$\alpha=2$',r'$3$',r'$4$',r'$3,\ \phi=0.48$']
for j,name in enumerate(['mixed2','mixed3','mixed4','flux']):
    rs=[r for r in rows if r['case']==name]
    y=lambda key:np.array([float(r[key]) for r in rs])
    c=[teal,blue,rust,'#82438f'][j]
    ax.errorbar(np.arange(5)+.17*(j-1.5),1000*(y('S')-y('reference')),yerr=1000*y('SE'),
                lw=0,elinewidth=.85,capsize=1.55,marker=['o','s','^','D'][j],color=c,mfc='white',ms=3.25,
                mew=.8,label=labels[j])
ax.set_xticks(range(5),['1','1,3','0,2','0,1,3','0,1,2,3'])
ax.set_xlim(-.54,4.54);ax.set_xlabel('Sites in $A$',labelpad=1.6)
ax.set_ylabel(r'$10^3\,(\widehat S_\alpha-S_\alpha^{\rm ED})$',labelpad=1.)
fig.legend(ncol=4,loc='upper center',columnspacing=.75,handlelength=1.4,bbox_to_anchor=(.544,.998))
fig.savefig(target/'paircheck_v33.pdf',metadata={'CreationDate':None})
