from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
here=Path(__file__).resolve().parent
dest=here.parent/'Overleaf'
data=json.loads((here/'observed.json').read_text())['rows']
ex=json.loads((here/'extra.json').read_text())['rows']
records=[r for r in data if r['epoch']==100 and r['model']=='hidden']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8395a5',
                     'text.color':'#192d40','xtick.color':'#263e50','ytick.color':'#263e50'})
teal='#00695F'
blue='#1A4D7A'
copper='#A14119'
r=next(r for r in records if (r['donor'],r['seed'],r['arm'])==(0,10000,'low'))
slices=[]
for g in ('target','precursor'):
    u=np.maximum(r[g]['mean'],0)
    slices.append([r[g]['rates'],u/u.sum()])
a=np.array(slices).transpose(1,0,2).reshape(4,8)
fig=plt.figure(figsize=(6.02,1.35))
ax=fig.add_axes([0.002,0.01,.996,.98])
ax.set_axis_off()
ax.set(xlim=(-3.58,8.03),ylim=(-.07,5.7))
ax.text(-3.55,5.26,'Neuron',fontweight='bold',va='center')
for j in range(8):
    ax.text(j+.5,5.26,str(j+1),ha='center',va='center',fontweight='bold')
for i,(v,c,label,group) in enumerate(zip(a,[blue,blue,teal,teal],['Active in','','Reliance','',''],['cDC2','Precursor','cDC2','Precursor'])):
    y=3.54-i*1.05-(i>1)*.35
    ax.text(-3.55,y+.48,label,va='center',fontweight='bold',color=c)
    ax.text(-.15,y+.48,group,ha='right',va='center')
    cmap=LinearSegmentedColormap.from_list('v',['#f1f4f6',c])
    for j,p in enumerate(v):
        ax.add_patch(plt.Rectangle((j+.02,y),.955,.975,facecolor=cmap(float(p)),lw=0))
        val=('<1' if 0<p<.005 else str(round(100*p)))+'%'
        ax.text(j+.5,y+.48,val,ha='center',va='center',color='white' if p>.55 else '#192d40',fontsize=8.2)
fig.savefig(dest/'neurons.pdf',metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)
def linepanel(ax,rows,k,title,color,letter,ylimits):
    d=np.array([[np.mean([r[k] for r in rows if r['arm']==arm and r['donor']==i]) for arm in ('high','low','weighted')] for i in range(8)])*100
    avg=d.mean(0)
    ax.set_title(letter+'   '+title,loc='left',fontweight='bold',fontsize=8.7,pad=7,color=color)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d9e0e6',lw=.52)
    ax.set_xticks([0,1,2],['1,000\n5%','100\n0.5%','100\n5%'])
    ax.tick_params(axis='both',length=0,pad=3.4,labelsize=7.9)
    ax.set_xlim(-.24,2.24)
    ax.set_ylim(*ylimits)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}%'))
    for vals in d:ax.plot(range(3),vals,'o-',ms=2.6,lw=.85,color='#9aaeb9',alpha=.73)
    ax.plot(range(3),avg,'o-',lw=2,ms=4.7,color=color)
    for x,y in enumerate(avg):
        ax.annotate(f'{y:.1f}',(x,y),xytext=(0,6 if (y>avg.mean()) else -11),textcoords='offset points',ha='center',fontweight='bold',fontsize=8.1,color=color,bbox=dict(boxstyle='round,pad=.04',fc='white',ec='none',alpha=.94))
fig,axs=plt.subplots(1,2,figsize=(6.02,1.9))
fig.subplots_adjust(left=.065,right=.989,bottom=.215,top=.84,wspace=.29)
linepanel(axs[0],records,'mean','Sharing across all eight neurons',blue,'A',(10,37))
linepanel(axs[1],ex,'c_own','Reliance on the top cDC2 neuron',teal,'B',(34,70))
fig.savefig(dest/'reliance.pdf',metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)
