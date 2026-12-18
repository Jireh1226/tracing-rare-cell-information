"""Paired summaries and figures for the audited, fixed rarity comparisons."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t,spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'output/hao/rarity_mechanism'
def load(p):return json.loads(p.read_text())
def donor_interval(values):
    a=np.asarray(values,float);rng=np.random.default_rng(20261118)
    b=rng.integers(0,len(a),(5000,len(a)))
    return {'mean':float(a.mean()),'ci95':np.quantile(a[b].mean(1),[.025,.975]).tolist(),'values':a.tolist()}
def seed_interval(values):
    a=np.asarray(values,float);margin=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return {'mean':float(a.mean()),'ci95':[float(a.mean()-margin),float(a.mean()+margin)],'values':a.tolist(),
            'scope':'seed variability conditional on four overlapping fitting folds'}

def main():
    audit=load(OUT/'AUDIT.json');assert audit['status']=='passed'
    ap={};geometry={};reconstruction={};geometry_rows=[];active_rows=[];linear_optimization=[]
    exposures=[];marker_contrasts=[];optimization=[]
    for fold in range(4):
        base=OUT/f'fold{fold}'
        for r in load(base/'RESULTS.json'):
            for donor,m in r['test'].items():
                for metric in ['AP','log_loss']:
                    ap[r['architecture'],r['seed'],r['condition'],r['target'],r['family'],metric,donor]=m[metric]
        for seed in range(3):
            for architecture in (['relu','linear'] if seed==0 else ['relu']):
                for condition in ['high','low','weighted']:
                    unit=base/f'{architecture}_{seed}_{condition}';geo=np.load(unit/'geometry.npz')
                    metrics=load(unit/'marker_metrics.json');pred=np.load(unit/'marker_predictions.npz')
                    for target in ['gdT','MAIT']:
                        # All donor/group copies have the same fitted geometry; one per marker.
                        symbols=sorted(set(r['symbol'] for r in metrics if r['target']==target))
                        for name in ['D','leverage','norm']:
                            v=[next(r for r in metrics if r['symbol']==s)[name] for s in symbols]
                            geometry[architecture,seed,condition,target,name,fold]=float(np.mean(v))
                            for s,x in zip(symbols,v):geometry_rows.append({'fold':fold,'seed':seed,'architecture':architecture,
                                'condition':condition,'target':target,'symbol':s,'metric':name,'value':x})
                        for donor in sorted(set(r['donor'] for r in metrics)):
                            rows=[r for r in metrics if r['target']==target and r['donor']==donor and r['group']=='target']
                            for metric in ['mse','mean_mse','no_own_mse','own_only_mse']:
                                reconstruction[architecture,seed,condition,target,metric,donor]=float(np.mean([r[metric] for r in rows]))
                    # Extra descriptive check: separate detected marker expression from zeros.
                    for jj,symbol in enumerate(pred['markers']):
                        positive=pred['actual'][:,jj]>0
                        for group,mask in [('detected',positive),('zero',~positive)]:
                            if not mask.any():continue
                            active_rows.append({'fold':fold,'seed':seed,'architecture':architecture,'condition':condition,
                                'symbol':str(symbol),'expression_group':group,'n':int(mask.sum()),
                                'mse':float(np.mean((pred['prediction'][mask,jj]-pred['actual'][mask,jj])**2)),
                                'no_own_mse':float(np.mean((pred['no_own'][mask,jj]-pred['actual'][mask,jj])**2)),
                                'own_only_mse':float(np.mean((pred['own_only'][mask,jj]-pred['actual'][mask,jj])**2))})
                    if architecture=='linear':linear_optimization.append({'fold':fold,'condition':condition,**load(unit/'optimization.json')})
                    optimization.append({'fold':fold,'seed':seed,'condition':condition,'architecture':architecture,**load(unit/'optimization.json')})
            hi=np.load(base/f'relu_{seed}_high/geometry.npz');lo=np.load(base/f'relu_{seed}_low/geometry.npz')
            v=hi['training_variance'];eligible=(v>0)&(~np.isin(hi['gene_symbol'],['TRGV9','TRDV2','TRDC','SLC4A10','TRAV1-2','LTK']))
            exposure=(v[eligible]-lo['training_variance'][eligible])/v[eligible]
            for metric in ['D','leverage']:
                rho=float(spearmanr(exposure,lo[metric][eligible]-hi[metric][eligible]).statistic)
                exposures.append({'fold':fold,'seed':seed,'metric':metric,'spearman':rho,'genes':int(eligible.sum())})
    donors=[f'P{i}' for i in range(1,9)]
    levels=[];contrasts=[];geolevels=[];geocontrasts=[];reconlevels=[];reconcontrasts=[]
    for arch in ['relu','linear']:
        seeds=list(range(3)) if arch=='relu' else [0]
        for target in ['gdT','MAIT']:
            for family in ['logistic','MLP']:
                for metric in ['AP','log_loss']:
                    vectors={}
                    for cond in ['high','low','weighted']:
                        vec=[np.mean([ap[arch,s,cond,target,family,metric,d] for s in seeds]) for d in donors]
                        vectors[cond]=np.asarray(vec)
                        levels.append({'architecture':arch,'target':target,'family':family,'metric':metric,
                                       'condition':cond,**donor_interval(vec)})
                    for a,b in [('low','high'),('weighted','low'),('weighted','high')]:
                        contrasts.append({'architecture':arch,'target':target,'family':family,'metric':metric,
                                          'contrast':a+'-'+b,**donor_interval(vectors[a]-vectors[b])})
            for metric in ['D','leverage','norm']:
                vectors={}
                for cond in ['high','low','weighted']:
                    vec=np.array([[geometry[arch,s,cond,target,metric,f] for f in range(4)] for s in seeds])
                    vectors[cond]=vec
                    geolevels.append({'architecture':arch,'target':target,'metric':metric,'condition':cond,
                                      'mean':float(vec.mean()),'seed_by_fold':vec.tolist()})
                for a,b in [('low','high'),('weighted','low'),('weighted','high')]:
                    delta=(vectors[a]-vectors[b]).mean(1)
                    stat=seed_interval(delta) if len(seeds)>1 else {'mean':float(delta.mean()),'values':delta.tolist(),'ci95':None}
                    geocontrasts.append({'architecture':arch,'target':target,'metric':metric,'contrast':a+'-'+b,**stat})
            for cond in ['high','low','weighted']:
                vecs={}
                for metric in ['mse','mean_mse','no_own_mse','own_only_mse']:
                    vec=[np.mean([reconstruction[arch,s,cond,target,metric,d] for s in seeds]) for d in donors]
                    vecs[metric]=np.asarray(vec)
                    reconlevels.append({'architecture':arch,'target':target,'condition':cond,'metric':metric,**donor_interval(vec)})
                for a,b,name in [('no_own_mse','mse','own_contribution_benefit'),
                                 ('own_only_mse','mse','other_genes_benefit'),('mean_mse','mse','gain_over_mean')]:
                    reconcontrasts.append({'architecture':arch,'target':target,'condition':cond,'contrast':name,
                                           **donor_interval(vecs[a]-vecs[b])})
    for arch in ['relu','linear']:
        for symbol in ['TRGV9','TRDV2','TRDC','SLC4A10','TRAV1-2','LTK']:
            seeds=range(3) if arch=='relu' else [0]
            for metric in ['D','leverage','norm']:
                for a,b in [('low','high'),('weighted','low')]:
                    delta=[]
                    for seed in seeds:
                        diff=[]
                        for fold in range(4):
                            match=lambda c:next(r['value'] for r in geometry_rows if r['architecture']==arch and
                                r['symbol']==symbol and r['metric']==metric and r['condition']==c and r['fold']==fold and r['seed']==seed)
                            diff.append(match(a)-match(b))
                        delta.append(float(np.mean(diff)))
                    stat=seed_interval(delta) if len(delta)>1 else {'mean':delta[0],'ci95':None,'values':delta}
                    marker_contrasts.append({'architecture':arch,'symbol':symbol,'metric':metric,'contrast':a+'-'+b,**stat})
    summary={'status':'complete','AP_and_logloss_levels':levels,'prediction_contrasts':contrasts,
        'geometry_levels':geolevels,'geometry_contrasts':geocontrasts,'marker_geometry_contrasts':marker_contrasts,
        'reconstruction_levels':reconlevels,'component_interventions':reconcontrasts,
        'all_gene_exposure':exposures,'linear_optimization':linear_optimization,'optimization':optimization,'audit':audit,
        'limits':['exploratory follow-up on previously inspected donors','3 ReLU seeds, 1 linear-control seed',
                  'donor intervals conditional on overlapping training folds','component removal is algebraic, not biological',
                  'geometry alone does not distinguish correlated pooling from superposition']}
    (OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (OUT/'GENE_DETAILS.json').write_text(json.dumps(geometry_rows,indent=2)+'\n')
    (OUT/'DETECTED_EXPRESSION_SENSITIVITY.json').write_text(json.dumps(active_rows,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    conds=['high','low','weighted'];names=['5%','0.5%','0.5%\nreweighted']
    g=[next(r['mean'] for r in geolevels if r['architecture']=='relu' and r['target']=='gdT' and r['metric']=='D' and r['condition']==c) for c in conds]
    axes[0].plot(range(3),g,'o-',color='#4477AA');axes[0].set_ylabel('Mean marker dimensionality')
    axes[0].set_title('Marker geometry')
    for ax,source,metric,title in [(axes[1],reconlevels,'mse','Marker reconstruction'),(axes[2],levels,'AP','Cell identification')]:
        chosen=[next(r for r in source if r['architecture']=='relu' and r['target']=='gdT' and r['metric']==metric
                  and r['condition']==c and (metric!='AP' or r['family']=='MLP')) for c in conds]
        means=np.array([r['mean'] for r in chosen]);lo=np.array([r['ci95'][0] for r in chosen]);hi=np.array([r['ci95'][1] for r in chosen])
        ax.errorbar(range(3),means,yerr=[means-lo,hi-means],fmt='o-',capsize=3,color='#4477AA')
        ax.set_title(title);ax.set_ylabel('Target-cell marker MSE' if metric=='mse' else 'Neural readout average precision')
    for ax in axes:
        ax.set_xticks(range(3),names);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Changing gamma-delta frequency and loss weight')
    fig.text(.5,.01,'Width 50; 3 seeds. MSE/AP bars: paired-donor bootstrap intervals; geometry is a fitting-fold mean.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.94]);fig.savefig(OUT/'rarity_comparison.png',dpi=180);fig.savefig(OUT/'rarity_comparison.pdf')
    print('SUMMARY_COMPLETE',flush=True)

if __name__=='__main__':main()
