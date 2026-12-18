"""Fixed-layout duration figures, rendered only after the numerical audit passes."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import digest,guard,now,save


def interval(values):
    a=np.asarray(values);assert len(a)==5 and np.isfinite(a).all()
    m=float(a.mean());h=float(t.ppf(.975,4)*a.std(ddof=1)/np.sqrt(5))
    return m,m-h,m+h


def draw(ax,rows,label,color,offset=0):
    rows=sorted(rows,key=lambda r:r['epoch'])
    x=np.array([r['epoch'] for r in rows]);y=np.array([r['mean'] for r in rows])
    lo=np.array([r['low'] for r in rows]);hi=np.array([r['high'] for r in rows])
    ax.errorbar(x+offset,y,yerr=np.stack([y-lo,hi-y]),label=label,color=color,
        marker='o',markersize=4,linewidth=1.3,capsize=3)


def render(geometry,summary,note):
    fig,axes=plt.subplots(2,3,figsize=(12.8,7.7))
    colors={'zero':'#777777','low':'#0072B2','high':'#009E73','weighted':'#D55E00'}
    labels={'zero':'No target AE examples','low':'0.5% target cells',
            'high':'5% target cells','weighted':'0.5%, reweighted'}
    for condition in ['zero','low','high','weighted']:
        rows=[]
        part=geometry[(geometry.gene=='PANEL')&(geometry.condition==condition)]
        for epoch,group in part.groupby('epoch'):
            m,lo,hi=interval(group.sort_values('seed').D)
            rows.append(dict(epoch=int(epoch),mean=m,low=lo,high=hi))
        assert {r['epoch'] for r in rows}=={400,800,1200,1600}
        draw(axes[0,0],rows,labels[condition],colors[condition])
    axes[0,0].set_title('A. Original marker panel')
    axes[0,0].set_ylabel('Mean dimensionality diagnostic A')
    axes[0,0].legend(fontsize=8,frameon=False)
    for ax,contrast,title,color in [
        (axes[0,1],'low minus high','B. Rarity contrast in A','#0072B2'),
        (axes[0,2],'weighted minus low','C. Weighting contrast in A','#D55E00')]:
        rows=[r for r in summary['geometry_contrasts'] if r['gene']=='PANEL' and r['contrast']==contrast]
        assert {r['epoch'] for r in rows}=={400,800,1600}
        draw(ax,rows,contrast,color);ax.set_title(title);ax.set_ylabel('Paired difference in A')
        ax.axhline(0,color='.5',linewidth=.8,linestyle=':')
    for ax,gene,letter in zip(axes[1],['PANEL','CLEC10A','CD1C'],['D','E','F']):
        for contrast,label,color,offset in [
            ('low minus zero','Rare-example increment','#0072B2',-12),
            ('weighted minus low','Weighting increment','#D55E00',12)]:
            rows=[r for r in summary['conditional_contrasts'] if r['gene']==gene and
                  r['decoder']=='conditional_affine' and r['subset']=='all_target' and
                  r['metric']=='variation_skill' and r['contrast']==contrast]
            assert {r['epoch'] for r in rows}=={400,800,1600}
            draw(ax,rows,label,color,offset)
        title='Original marker panel' if gene=='PANEL' else gene+' (exploratory)'
        ax.set_title(letter+'. '+title)
        ax.set_ylabel('Increment in normalized variation score')
        ax.axhline(0,color='.5',linewidth=.8,linestyle=':')
    axes[1,0].legend(fontsize=8,frameon=False)
    for i,ax in enumerate(axes.flat):
        ax.set_xlabel('Training epoch')
        ax.set_xticks([400,800,1200,1600] if i==0 else [400,800,1600])
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.16)
        ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3),useMathText=True)
    fig.suptitle('Training-duration sensitivity: width-8 ReLU autoencoder',fontsize=14)
    fig.text(.5,.018,note,ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.055,1,.95],h_pad=2.0,w_pad=1.8)
    return fig,axes


def main(root):
    folder=HERE/'temporal';analysis=folder/'analysis_v2'
    audit=json.loads((folder/'INDEPENDENT_AUDIT.json').read_text())
    assert audit['status']=='passed'
    output=folder/'figures';output.mkdir(exist_ok=True)
    if (output/'MANIFEST.json').exists():raise RuntimeError('Preserve completed figures')
    gp=analysis/'geometry_seed_means.csv';sp=analysis/'SUMMARY.json'
    geometry=pd.read_csv(gp);summary=json.loads(sp.read_text())
    note=('Bottom row: conditional affine readouts. Vertical scales differ; paired points are offset for visibility.\n'
          '95% t intervals across five seeds, conditional on eight donors. '
          'Later epochs do not replace original tests.')
    fig,_=render(geometry,summary,note)
    for extension in ['png','pdf']:fig.savefig(output/f'duration_summary.{extension}',dpi=170)
    plt.close(fig)
    save(output/'MANIFEST.json',dict(utc=now(),source_sha256=digest(__file__),
        input_hashes={str(p.relative_to(root)):digest(p) for p in [gp,sp,folder/'INDEPENDENT_AUDIT.json']},
        figure_scope='All specified endpoints; 1200 is shown only as the geometry trajectory diagnostic.',
        caveats=note,output_hashes={p.name:digest(p) for p in output.iterdir() if p.suffix in ['.png','.pdf']}))
    print('Duration figures written; inspect their rendering before reporting.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    main(guard(parser.parse_args().root))
