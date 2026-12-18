"""One numerical synthesis; no fitting, selection or adaptive stopping."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from common import digest,guard,now,save


def ci(values):
    a=np.asarray(values,dtype=float)
    assert len(a)==5 and np.isfinite(a).all()
    m=a.mean();h=t.ppf(.975,4)*a.std(ddof=1)/np.sqrt(5)
    return {'mean':float(m),'lower':float(m-h),'upper':float(m+h),'values':a.tolist()}


def condition_contrasts(df,metric,keys):
    results=[]
    for vals,g in df.groupby(keys,dropna=False):
        if not isinstance(vals,tuple):vals=(vals,)
        p=g.groupby(['seed','condition'])[metric].mean().unstack()
        for name,a,b in [('low_minus_high','low','high'),('weighted_minus_low','weighted','low'),
                         ('low_minus_zero','low','zero'),('high_minus_zero','high','zero'),
                         ('weighted_minus_zero','weighted','zero')]:
            if a in p and b in p:
                results.append(dict(zip(keys,vals))|{'contrast':name,'metric':metric,
                    'reference_mean':float(p[b].mean()),**ci(p[a]-p[b])})
    return results


def original_and_zero(root,name,filename):
    return pd.concat([pd.read_csv(root/f'amendment_v2/{name}_{s}/{filename}')
                      for s in ['original','zero']],ignore_index=True)


def main(root):
    out=root/'amendment_v2/integrated';out.mkdir(parents=True,exist_ok=True)
    required=['analysis_original','analysis_zero','decoder_original','decoder_zero',
              'retention_original','retention_zero','synthetic','zero_readouts','linear_frontier']
    for name in required:
        assert json.loads((root/f'amendment_v2/{name}/SUMMARY.json').read_text())['status']=='complete',name
    geo=original_and_zero(root,'analysis','geometry.csv')
    ret=original_and_zero(root,'analysis','retention.csv')
    sources={f'{name}/SUMMARY.json':digest(root/f'amendment_v2/{name}/SUMMARY.json') for name in required}
    results={'utc':now(),'sources':sources,'scope':'Exploratory follow-up on the same eight donors; five paired seeds',
             'integrator_sha256':digest(__file__),'common_sha256':digest(Path(__file__).with_name('common.py'))}

    results['gene_geometry']=condition_contrasts(geo,'D',['model','width','checkpoint','gene'])
    results['gene_retention']=condition_contrasts(ret,'retention',['model','width','checkpoint','gene'])
    # Restore the original panel estimand: ratio of mean squared errors within
    # each donor, followed by an equal donor average, not mean per-gene ratios.
    panel=ret.groupby(['model','width','checkpoint','seed','condition','donor'])[['mse','constant_mse']].mean().reset_index()
    panel['retention']=1-panel.mse/panel.constant_mse
    results['panel_retention']=condition_contrasts(panel,'retention',['model','width','checkpoint'])
    panel.to_csv(out/'panel_retention_donor.csv',index=False)
    # Check the original aggregation against its original saved selected model result.
    old=pd.read_csv(root/'results/analysis_v1/donor_summaries.csv')
    old['width']=old.width_role.map({'primary':8,'sensitivity':128})
    original=panel[(panel.checkpoint=='selected')&(panel.model!='pca')&(panel.condition!='zero')]
    joined=original.merge(old,on=['model','width','seed','condition','donor'],validate='one_to_one')
    assert len(joined)==len(old)==360
    np.testing.assert_allclose(joined.retention,joined.retention_score,rtol=1e-10,atol=1e-12)

    # Same donor/seed comparison of the exposure increment in the two encoders.
    dd=ret[(ret.width==8)&(ret.model.isin(['relu','linear']))]
    interaction=[]
    for (checkpoint,gene),g in dd.groupby(['checkpoint','gene']):
        p=g.groupby(['seed','model','condition']).retention.mean().unstack(['model','condition'])
        delta=(p[('relu','low')]-p[('relu','zero')])-(p[('linear','low')]-p[('linear','zero')])
        interaction.append({'checkpoint':checkpoint,'gene':gene,'contrast':'difference_in_low_minus_zero',**ci(delta)})
    results['exposure_by_model_interaction']=interaction

    rc=original_and_zero(root,'retention','donor_gene_scores.csv')
    decoder=[]
    for keys,g in rc.groupby(['model','width','condition','population','gene']):
        p=g.groupby(['seed','decoder']).original_skill.mean().unstack()
        for comparator in ['affine_refit','affine_clipped','without_relu']:
            decoder.append(dict(zip(['model','width','condition','population','gene'],keys))|
                {'contrast':'original_minus_'+comparator,**ci(p.original-p[comparator])})
    results['decoder_contrasts']=decoder
    rr=rc[rc.decoder=='original'].groupby(['model','width','condition','population','gene','seed'])[
        ['original_skill','target_mean_skill','within_population_R2']].mean().reset_index()
    rr.to_csv(out/'retention_reference_seed_means.csv',index=False)

    zero=pd.read_csv(root/'amendment_v2/zero_readouts/donor_scores.csv')
    ap=old.melt(id_vars=['model','width','seed','condition','donor'],value_vars=['MLP_AP','linear_AP'],var_name='family',value_name='AP')
    ap.family=ap.family.map({'MLP_AP':'mlp','linear_AP':'linear'})
    ap=pd.concat([ap,zero[['model','width','seed','condition','donor','family','AP']]],ignore_index=True)
    results['classifier_AP']=condition_contrasts(ap,'AP',['model','width','family'])
    ap.groupby(['model','width','seed','condition','family']).AP.mean().reset_index().to_csv(out/'AP_seed_means.csv',index=False)

    synthetic=json.loads((root/'amendment_v2/synthetic/SUMMARY.json').read_text())['records']
    sy=pd.DataFrame([{k:r[k] for k in ['seed','regime','width','relu','condition','checkpoint']}|
                    {'D':r['D'][0],'R':r['retention'][0]} for r in synthetic])
    results['synthetic_D']=condition_contrasts(sy,'D',['regime','width','relu','checkpoint'])
    results['synthetic_R']=condition_contrasts(sy,'R',['regime','width','relu','checkpoint'])
    sy.to_csv(out/'synthetic_target_metrics.csv',index=False)
    results['counts']={'geometry_rows':len(geo),'retention_rows':len(ret),'original_aggregation_matches':len(joined),
                       'zero_fits':45,'synthetic_fits':180,'decoder_condition_records':len(rc)}
    figures(root,out,geo,ret,sy)
    save(out/'SUMMARY.json',results)
    print(json.dumps({'integrated':'complete','counts':results['counts']}))


def figures(root,out,geo,ret,sy):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150})
    exposure=pd.read_csv(root/'amendment_v2/analysis_original/exposure.csv')
    exp=exposure[exposure.condition=='high'].groupby('gene').target_expressor_fraction.mean()
    selected=geo[(geo.model=='relu')&(geo.width==8)&(geo.checkpoint=='400')]
    points=[]
    for gene,g in selected.groupby('gene'):
        p=g.groupby(['seed','condition']).D.mean().unstack();c=ci(p.low-p.high)
        points.append((gene,exp[gene],c['mean'],c['lower'],c['upper']))
    points=sorted(points,key=lambda r:r[1]);names=[p[0] for p in points]
    fig,ax=plt.subplots(1,2,figsize=(9,7),sharey=True)
    y=np.arange(len(points));color=['#234f70' if p[1]>=.5 else '#8b8b8b' for p in points]
    ax[0].barh(y,[p[1] for p in points],color=color);ax[0].set_yticks(y,names)
    ax[0].set_xlabel('cDC2 share of expressing training cells at 5%')
    ax[1].errorbar([p[2] for p in points],y,xerr=np.array([[p[2]-p[3] for p in points],[p[4]-p[2] for p in points]]),fmt='o',color='#234f70',ms=3)
    ax[1].axvline(0,color='black',lw=.7);ax[1].set_xlabel('D at 0.5% minus D at 5%')
    fig.suptitle('All original markers: exposure and geometry change at epoch 400')
    fig.tight_layout();fig.savefig(out/'marker_exposure_and_geometry.png');fig.savefig(out/'marker_exposure_and_geometry.pdf');plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
    for ax,gene in zip(axes,['CLEC10A','CD1C']):
        for model,offset,color in [('relu',-.08,'#234f70'),('linear',.08,'#a35b2a')]:
            g=ret[(ret.gene==gene)&(ret.width==8)&(ret.checkpoint=='400')&(ret.model==model)]
            p=g.groupby(['seed','condition']).retention.mean().unstack()
            c=[ci(p[name]) for name in ['zero','low','high','weighted']]
            ax.errorbar(np.arange(4)+offset,[v['mean'] for v in c],yerr=np.array([[v['mean']-v['lower'] for v in c],[v['upper']-v['mean'] for v in c]]),fmt='o-',label=model,color=color)
        ax.set_title(gene);ax.set_xticks(range(4),['0%','0.5%','5%','0.5%\nweighted']);ax.axhline(0,color='black',lw=.7)
    axes[0].set_ylabel('Skill against the population training mean');axes[1].legend()
    fig.suptitle('Rare-example exposure and marker reconstruction')
    fig.tight_layout();fig.savefig(out/'zero_target_retention.png');fig.savefig(out/'zero_target_retention.pdf');plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(8,3.5),sharey=True)
    for ax,relu in zip(axes,[False,True]):
        table=sy[(sy.width==8)&(sy.checkpoint=='400')&(sy.relu==relu)].groupby(['regime','condition']).R.mean().unstack()
        table=table.loc[['independent','matched_marginals','correlated'],['high','low','weighted']]
        im=ax.imshow(table,vmin=-.05,vmax=1,cmap='Blues');ax.set_title('ReLU decoder' if relu else 'Linear decoder')
        ax.set_xticks(range(3),['5%','0.5%','weighted']);ax.set_yticks(range(3),['Independent','Matched marginals','Correlated'])
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{table.iloc[i,j]:.2f}',ha='center',va='center',color='white' if table.iloc[i,j]>.6 else 'black')
    fig.suptitle('Synthetic target reconstruction skill at width 8')
    fig.tight_layout();fig.savefig(out/'synthetic_controls.png');fig.savefig(out/'synthetic_controls.pdf');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(guard(a.root))
