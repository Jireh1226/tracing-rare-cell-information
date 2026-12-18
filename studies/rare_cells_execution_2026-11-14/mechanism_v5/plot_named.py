"""Display the completed, audited fixed-distribution interaction contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
df=pd.read_csv(here/'named_scores/contrasts.csv')
df=df[(df['mode']=='full')&(df.metric=='variation_skill')]
fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,sharex=True)
colors={'factual':'#234f72','permuted':'#a56430'}
for ax,gene in zip(axes,['CLEC10A','CD1C']):
    for j,contrast in enumerate(['priority_factual','priority_shuffled','interaction']):
        for distribution,offset in [('factual',.12),('permuted',-.12)]:
            r=df[(df.gene==gene)&(df.contrast==contrast)&(df.distribution==distribution)].iloc[0]
            ax.errorbar(r['mean'],2-j+offset,
                xerr=np.array([[r['mean']-r.low],[r.high-r['mean']]]),fmt='o',capsize=3,
                color=colors[distribution],label=distribution.capitalize()+' evaluation' if j==0 else None)
    ax.axvline(0,color='0.5',lw=.8)
    ax.set_title(gene)
    ax.set_yticks([2,1,0],['Priority benefit:\nfactual training','Priority benefit:\nreassigned training','Difference\nof benefits'])
    ax.set_xlabel('Change in within-donor variation skill')
    ax.grid(axis='x',alpha=.15)
    ax.spines[['top','right']].set_visible(False)
axes[1].legend(frameon=False,fontsize=8,loc='upper right')
fig.suptitle('Training relationships contribute differently to the two genes',fontsize=12)
fig.subplots_adjust(left=.18,right=.98,top=.83,bottom=.25,wspace=.15)
fig.text(.18,.035,'Same 500-cell readout; fixed evaluation distributions. Paired 95% intervals over five seeds, conditional on eight donors.\nExploratory named markers. A positive benefit does not guarantee positive absolute recovery.',fontsize=8,color='0.25')
out=here/'figures';out.mkdir(exist_ok=True)
fig.savefig(out/'named_correlations.png',dpi=180)
fig.savefig(out/'named_correlations.pdf')
plt.close(fig)
