"""Display the prespecified curve without selecting favorable models or markers."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run(root):
    folder=root/'mechanism_v5';a=pd.read_csv(folder/'readout_budget/summary/levels.csv')
    a=a[(a.encoder=='factorial')&(a.corner=='both')&(a.metric=='variation_skill')]
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    fig.subplots_adjust(left=.065,right=.985,bottom=.13,top=.82,wspace=.28,hspace=.48)
    conditions=[('m0_c0','Uniform','#333333'),('m1_c0','Marker-output priority','#2870a1'),
                ('m0_c1','Other-output priority','#ae7036'),('m1_c1','Whole-cell priority','#629260')]
    for row,distribution in enumerate(['factual','randomized']):
        for col,gene in enumerate(['CLEC10A','CD1C','PANEL']):
            ax=axes[row,col]
            for condition,label,color in conditions:
                sub=a[(a.distribution==distribution)&(a.gene==gene)&(a.condition==condition)]
                curve=sub.set_index('cohort').loc[['n100','n250','n500']]
                ax.errorbar([100,250,500],curve['mean'],yerr=[curve['mean']-curve.low,curve.high-curve['mean']],
                            label=label,color=color,marker='o',capsize=2,linewidth=1.3,markersize=4)
                control=sub[sub.cohort=='balanced100_mean'].iloc[0]
                ax.plot(110,control['mean'],marker='D',markerfacecolor='white',markeredgecolor=color,markersize=5)
            ax.axhline(0,color='#999999',linewidth=.7)
            ax.set_title(('Factual expression' if row==0 else 'Reassigned marker')+' | '+gene,fontsize=11)
            ax.set_xlabel('Readout training cells');ax.set_xticks([100,250,500])
            ax.set_ylabel('Normalized recovered variation',fontsize=10)
            ax.spines[['top','right']].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.015),ncol=4,frameon=False,fontsize=10)
    fig.suptitle('Readout-budget sensitivity on fixed encoders\nNormalized by factual marker variance. Hollow diamonds: balanced 100-cell controls (offset).\n95% seed intervals are conditional on eight donors.',fontsize=11)
    out=folder/'figures';out.mkdir(exist_ok=True)
    for ext in ['png','pdf']:fig.savefig(out/f'readout_budget.{ext}',dpi=160)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);run(p.parse_args().root)
