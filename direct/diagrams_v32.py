"""Vector drawings of replica boundary conditions and the conditional measurement."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as MPath
import numpy as np
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','font.size':8,'pdf.fonttype':42})
navy='#182f42'; teal='#007566'; blue='#2855a5'; rust='#b34619'; gray='#718496';line='#ccd8df'
def picture(w,h):
    global fig,ax
    fig=plt.figure(figsize=(w/72.,h/72.))
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,w),ylim=(0,h),aspect='equal');ax.axis('off')
def text(x,y,s,c=navy,size=8,bold=False,ha='center',**kw):
    ax.text(x,y,s,fontsize=size,va='center',ha=ha,color=c,fontweight='bold' if bold else 'normal',**kw)
def link(a,b,c=navy,lw=1.2,style='-'):
    ax.plot([a[0],b[0]],[a[1],b[1]],c=c,lw=lw,linestyle=style,solid_capstyle='round')
def arrow(a,b,c=navy,rad=0,lw=1.15,style='-'):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,linewidth=lw,
        linestyle=style,shrinkA=0,shrinkB=0,color=c,connectionstyle=f'arc3,rad={rad}'))
def node(x,y,s,c=navy,r=7,fill='white',sz=8):
    ax.add_patch(Circle((x,y),radius=r,ec=c,fc=fill,lw=1.05,zorder=4))
    text(x,y,s,c,sz,True,zorder=5)
def save(name):
    fig.savefig(out/(name+'_v32.pdf'),metadata={'CreationDate':None});plt.close(fig)
picture(246,134)
for idx,x in enumerate([61,185]):
    c=rust if idx==0 else teal
    text(x,125,['(a)  Separate replicas','(b)  Reconnected site'][idx],size=8.1,bold=True)
    for r,y in enumerate([91,39]):
        left=idx*r
        text(x-49,y,r'$r='+str(r)+'$',gray,7.2)
        arrow((x-19,y),(x+27,y),blue)
        text(x+3,y+8,'$X$',blue,8)
        node(x-26,y,str(left));node(x+34,y,str(1-left))
    if not idx:
        for y in (91,39):
            arrow((x+32,y-8),(x-24,y-8),c,-.48,1.,'--')
            text(x+4,y-21,r'$\times$',c,11,True,bbox=dict(facecolor='white',edgecolor='none',pad=0.2))
    else:
        arrow((x+34,83),(x-24,46),c,.20)
        arrow((x+34,47),(x-24,84),c,-.20)
    text(x,6,[r'$\delta_0=\delta_1=1$  •  forbidden',r'$\delta_0+\delta_1=0\ \ (\mathrm{mod}\ 2)$'][idx],c,7.3)
link((122,7),(122,131),line,.65)
save('reconnect')

picture(246,115)
text(3,106,'(a)  One replica at a time',bold=True,ha='left')
for j in (0,1):
    for i in (0,1):
        x,y=21+49*i,23+53*j
        arrow((x+9,y),(x+40,y),blue)
        text(x+24.5,y+8,('a','b')[i],blue,8.2,True)
for i in range(3):
    x=21+49*i
    arrow((x,33),(x,66),teal)
    text(x-7,50,'c',teal,8.2,True)
    for j in (0,1):node(x,23+53*j,f'{i},{j}',navy,9,sz=7)
link((140,6),(140,112),line,.65)
text(193,106,'(b)  Ordered words',bold=True)
for y,seq in zip((78,50,22),('cab','acb','abc')):
    for j,a in enumerate(seq):
        x=164+j*29
        if j!=2:arrow((x+9,y),(x+19,y),gray,lw=.8)
        node(x,y,a,teal if a=='c' else blue,8)
save('orders')

picture(246,112)
for p,x in enumerate((41,123,205)):
    text(x,103,['(a)  Original','(b)  Cycle','(c)  Replacement'][p],bold=True,size=7.9)
    pts=[(x-20,78),(x+20,78),(x+20,38),(x-20,38)]
    for j in range(4):
        c=blue if j<2 else rust
        use=p==1 or (p==0 and j<2) or (p==2 and j>=2)
        a,b=pts[j],pts[(j+1)%4]
        link(a,b,c if use else line,2.4 if use else .9,'-' if use else ':')
        if use:
            mid=np.mean([a,b],axis=0)
            dx,dy=[(0,7),(7,0),(0,-7),(-7,0)][j]
            text(mid[0]+dx,mid[1]+dy,'abcd'[j],c,8,True)
    for i,(u,v) in enumerate(pts):
        ax.add_patch(Circle((u,v),3.5,ec=navy,fc=navy if i%2==0 else 'white',lw=1,zorder=5))
    text(x,12,[r'$P_bP_a$',r'$P_dP_cP_bP_a=I$',r'$P_dP_c$'][p],size=8.5)
for x in (82,164):link((x,6),(x,110),line,.65)
save('cycle')

# One-qubit graph. No operators gives two loops versus one. A field
# vertex on each copy breaks both loops so either wiring has two colors
# to be chosen independently for each of the two connected components.
picture(246,164)
for i,x in enumerate([80,188]):
    text(x,156,['(a)  No letters','(b)  Two fields'][i],bold=True,size=8)
    for j,y in enumerate([119,56]):
        for r,dy in enumerate((10,-10)):
            c=[blue,teal][r] if (i or not j) else blue
            if not i:
                link((x-25,y+dy),(x+25,y+dy),c,1.7)
            else:
                lcol=[blue,teal][1-r] if j else c
                link((x-25,y+dy),(x-4,y+dy),lcol,1.7)
                link((x+4,y+dy),(x+25,y+dy),c,1.7)
                for dx in [-4,4]:
                    ax.add_patch(Circle((x+dx,y+dy),1.65,ec=navy,fc='white',lw=.7,zorder=5))
            if j==0:
                arrow((x+25,y+dy),(x-25,y+dy),c,.37 if r==0 else -.37,1.1)
            else:
                # Put the return arcs outside the two paths. The white
                # underlay at the crossover indicates no graph vertex.
                offset=1 if r==0 else -1
                path=MPath([(x+25,y+dy),(x+38,y+dy),(x+38,y+offset*21),
                   (x+13,y+offset*21),(x-13,y-offset*21),(x-38,y-offset*21),
                   (x-38,y-dy),(x-25,y-dy)],
                   [1,4,4,4,2,4,4,4])
                for lw,col in [(3.0,'white'),(1.25,c)]:
                    ax.add_patch(PathPatch(path,ec=col,fc='none',lw=lw,zorder=2+r*.2))
                ax.add_patch(FancyArrowPatch((x-31,y-dy),(x-24,y-dy),arrowstyle='-|>',mutation_scale=6,linewidth=.8,shrinkA=0,shrinkB=0,color=c,zorder=6))
        text(x+46,y,'$c='+str(1 if j and not i else 2)+'$',size=7.2)
    text(x,13,[r'$p_A=1/3$',r'$p_A=1/2$'][i],size=8.5,bold=True)
text(14,119,r'$\varnothing$',size=10); text(14,56,'$A$',size=9)
link((28,6),(28,161),line,.6);link((135,6),(135,161),line,.6)
save('colors')
