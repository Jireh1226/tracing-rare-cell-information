"""Paired contrasts from the completed, audited support factorial."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
a=pd.read_csv(HERE/'support_scores/contrasts.csv')
a=a[(a['mode']=='full')&(a.metric=='variation_gain_normalized')]
contrasts=['mass_at_low_support','mass_at_high_support','support_at_low_mass','support_at_high_mass']
labels=['Raise loss share, 100 cells','Raise loss share, 1,000 cells','Add distinct cells, low share','Add distinct cells, high share']
colors=['#234f72','#234f72','#85603c','#85603c']
fig,axes=plt.subplots(1,3,figsize=(11,4),sharey=True)
for ax,gene in zip(axes,['CLEC10A','CD1C','PANEL']):
    for i,c in enumerate(contrasts):
        r=a[(a.gene==gene)&(a.contrast==c)].iloc[0]
        ax.errorbar(r['mean'],3-i,xerr=np.array([[r['mean']-r.low],[r.high-r['mean']]]),fmt='o',
            color=colors[i],capsize=3,markersize=5,lw=1.4)
    ax.axvline(0,color='0.5',lw=.8);ax.set_title('20-marker panel' if gene=='PANEL' else gene,fontsize=11)
    ax.set_yticks(range(4),labels[::-1]);ax.grid(axis='x',alpha=.15);ax.set_ylim(-.5,3.5)
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel('Change in recoverable variation\n(normalized by reference MSE)',fontsize=9)
fig.suptitle('Loss priority and distinct training support have different effects',fontsize=12,y=.97)
fig.subplots_adjust(left=.23,right=.98,top=.84,bottom=.24,wspace=.28)
fig.text(.23,.035,'Full-code affine readout, same 100 reserved cells. Paired 95% intervals over five seeds, conditional on eight donors.\nHorizontal ranges differ. Exploratory follow-up; unresolved intervals do not establish equivalence.',fontsize=8,color='0.25')
out=HERE/'figures';out.mkdir(exist_ok=True)
fig.savefig(out/'support_mass.png',dpi=180);fig.savefig(out/'support_mass.pdf');plt.close(fig)
