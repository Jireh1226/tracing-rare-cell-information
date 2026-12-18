"""Display all prespecified objective corners, with paired-seed uncertainty."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent

a=pd.read_csv(HERE/'output_scores/summary/scores_levels.csv')
a=a[(a.readout_set=='reserved')&(a.metric=='skill')]
fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharex=True)
corners=[(0,0),(1,0),(0,1),(1,1)]
labels=['Uniform','Marker\npriority','Other-gene\npriority','Whole-cell\npriority']
for ax,gene in zip(axes,['PANEL','CLEC10A','CD1C']):
    for mode,offset,color in [('full',-.06,'#1f77b4'),('context',.06,'#b45b21')]:
        s=a[(a.gene==gene)&(a['mode']==mode)].set_index(['m','c']).loc[corners]
        ax.errorbar(np.arange(4)+offset,s['mean'],yerr=np.vstack([s['mean']-s.low,s.high-s['mean']]),
                    marker='o',capsize=3,lw=1.2,color=color,label='Full embedding' if mode=='full' else 'Marker input excluded')
    ax.axhline(0,color='0.6',lw=.6);ax.set_title('20-marker panel' if gene=='PANEL' else gene)
    ax.set_xticks(range(4),labels,fontsize=8);ax.spines[['top','right']].set_visible(False)
    ax.set_ylabel('Held-out reconstruction skill')
axes[-1].legend(frameon=False,fontsize=8)
fig.suptitle('Which reconstruction priorities change accessible marker information?')
fig.tight_layout();out=HERE/'figures';out.mkdir(exist_ok=True)
fig.savefig(out/'output_priority_readouts.png',dpi=180)
fig.savefig(out/'output_priority_readouts.pdf')
