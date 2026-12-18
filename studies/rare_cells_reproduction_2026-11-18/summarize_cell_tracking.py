"""Readable paired neighbourhood summaries with barcode-level trajectories."""
from pathlib import Path
import json
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'output/hao/cell_tracking'
def load(p):return json.loads(p.read_text())
def interval(a):
    a=np.asarray(a,float);draw=np.random.default_rng(18).integers(0,len(a),(5000,len(a)))
    return {'mean':float(a.mean()),'ci95':np.quantile(a[draw].mean(1),[.025,.975]).tolist(),'donors':a.tolist()}
def label(name):
    if name.startswith('relu_') or name.startswith('linear_') or name.startswith('PCA_'):
        arch,seed,cond=name.split('_');return arch+'_'+cond,int(seed)
    return name,0

def main():
    audit=load(OUT/'AUDIT.json');assert audit['status']=='passed'
    rows=[];trajectories=[];rotation=[]
    for fold in range(4):
        base=OUT/f'fold{fold}'
        with np.load(base/'identities.npz') as loaded:ids={k:loaded[k] for k in loaded.files}
        for stage in ['natural','controlled']:rows+=load(base/f'RESULTS_{stage}.json')
        for name in sorted(set(r['model'] for r in rows if r['fold']==fold)):
            change=load(base/name/'DONE.json')['coordinate_profile_change_under_rotation']
            if change is not None:rotation.append({'fold':fold,'model':name,'relative_profile_change':change})
        arrays={}
        for cond in ['high','low','weighted']:
            for metric in ['purity15','purity50','centroid_margin']:
                arrays[cond,metric]=np.mean([np.load(base/f'relu_{seed}_{cond}/cell_metrics_original.npz')[metric] for seed in range(3)],axis=0)
        for i,cell in enumerate(ids['query_id']):
            r={'cell_id':str(cell),'donor':str(ids['query_donor'][i]),'cell_type':str(ids['query_label'][i])}
            for (cond,metric),a in arrays.items():r[f'{cond}_{metric}']=float(a[i])
            trajectories.append(r)
    with (OUT/'CELL_TRAJECTORIES.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(trajectories[0]));writer.writeheader();writer.writerows(trajectories)
    for r in rows:r['group'],r['seed']=label(r['model'])
    donors=[f'P{i}' for i in range(1,9)];groups=sorted(set(r['group'] for r in rows))
    levels=[];effects=[];comparisons=[]
    for target in ['gdT','MAIT']:
        for group in groups:
            values={}
            for variant in ['original','markers_removed','matched_removed']:
                for metric in ['purity15','purity50','centroid_margin']:
                    a=[np.mean([r[metric] for r in rows if r['target']==target and r['group']==group and r['variant']==variant and r['donor']==d]) for d in donors]
                    values[variant,metric]=np.asarray(a)
                    levels.append({'target':target,'group':group,'variant':variant,'metric':metric,**interval(a)})
            for variant in ['markers_removed','matched_removed']:
                for metric in ['purity15','purity50','centroid_margin']:
                    effects.append({'target':target,'group':group,'variant':variant,'metric':metric,
                        **interval(values[variant,metric]-values['original',metric])})
        for arch in ['relu','linear','PCA']:
            for a,b in [('low','high'),('weighted','low'),('weighted','high')]:
                for metric in ['purity15','purity50','centroid_margin']:
                    take=lambda c:np.asarray(next(r['donors'] for r in levels if r['target']==target and r['group']==arch+'_'+c and r['variant']=='original' and r['metric']==metric))
                    comparisons.append({'target':target,'architecture':arch,'contrast':a+'-'+b,'metric':metric,**interval(take(a)-take(b))})
    changes=[]
    for target in ['gdT','MAIT']:
        part=[r for r in trajectories if r['cell_type']==target]
        delta=np.array([r['low_purity15']-r['high_purity15'] for r in part])
        changes.append({'target':target,'cells':len(part),'fraction_losing_target_neighbors':float(np.mean(delta< -1e-12)),
            'fraction_gaining_target_neighbors':float(np.mean(delta>1e-12)),
            'scope':'descriptive cell fractions, not independent-cell inference'})
    neighbor_types=[]
    for group in ['expression','PCA_high','relu_high','relu_low','relu_weighted']:
        names=sorted(set(k for r in rows if r['group']==group and r['target']=='gdT' and r['variant']=='original' for k in r['neighbor_types']))
        for name in names:
            per=[]
            for donor in donors:
                selected=[r for r in rows if r['group']==group and r['target']=='gdT' and r['variant']=='original' and r['donor']==donor]
                per.append(np.mean([r['neighbor_types'].get(name,0)/(15*r['cells']) for r in selected]))
            neighbor_types.append({'group':group,'neighbor_type':name,'fraction':float(np.mean(per))})
    summary={'status':'complete','levels':levels,'perturbation_effects':effects,'rarity_comparisons':comparisons,
        'cell_change_fractions':changes,'gdT_neighbor_composition':neighbor_types,'rotation_checks':rotation,'audit':audit,
        'interpretation':'Label-balanced training reference, not population prevalence. Cell identities are paired; donor summaries average seeds first. Coordinate sharing alone is basis-dependent. Component removal is an algebraic perturbation.'}
    (OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    chosen=['expression','PCA_high','relu_high','relu_low','relu_weighted']
    names=['Input','PCA\n5%','AE\n5%','AE\n0.5%','AE 0.5%\nreweighted']
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,target,title in zip(axes,['gdT','MAIT'],['Gamma-delta cells','MAIT cells']):
        selected=[next(r for r in levels if r['target']==target and r['group']==g and r['variant']=='original' and r['metric']=='purity15') for g in chosen]
        y=np.array([r['mean'] for r in selected]);lo=np.array([r['ci95'][0] for r in selected]);hi=np.array([r['ci95'][1] for r in selected])
        ax.errorbar(range(5),y,yerr=[y-lo,hi-y],fmt='o',capsize=3,color='#4477AA')
        ax.set_xticks(range(5),names);ax.set_ylim(0,1);ax.set_title(title);ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Same-type fraction among 15 neighbours')
    fig.suptitle('Following the same held-out cells through compression')
    fig.text(.5,.01,'Fixed label-balanced reference from fitting donors; width 50; donor-bootstrap intervals.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.94]);fig.savefig(OUT/'cell_neighborhoods.png',dpi=180);fig.savefig(OUT/'cell_neighborhoods.pdf')
    plt.close(fig)
    # Fixed fold/condition, selected on reference profiles only, not held-out outcomes.
    profile=np.load(OUT/'fold0/relu_0_high/coordinates.npz')
    original=profile['centroid_profiles'];rotated=profile['rotated_profiles']
    columns=np.argsort(-np.var(original,axis=0),kind='stable')[:12]
    scale=float(max(np.abs(original[:,columns]).max(),np.abs(rotated[:,columns]).max()))
    fig,axes=plt.subplots(1,2,figsize=(11,7),sharey=True)
    for ax,values,title in zip(axes,[original,rotated],['Learned coordinates','After an equivalent rotation']):
        im=ax.imshow(values[:,columns],aspect='auto',cmap='RdBu_r',vmin=-scale,vmax=scale)
        ax.set_title(title);ax.set_xticks(range(12),[str(c+1) for c in columns],fontsize=8)
        ax.set_xlabel('Embedding coordinate');ax.set_yticks(range(len(profile['types'])),profile['types'],fontsize=8)
    fig.suptitle('Coordinate profiles can change while cell distances stay the same')
    fig.text(.5,.02,'Fold 0, 5% condition, seed 0. Centered reference-type means. Rotation preserves all cell distances.',ha='center',fontsize=9)
    fig.subplots_adjust(bottom=.12,top=.9,wspace=.08,right=.88,left=.2)
    bar=fig.add_axes([.91,.2,.015,.6]);fig.colorbar(im,cax=bar,label='Mean centered coordinate value')
    fig.savefig(OUT/'coordinate_profiles.png',dpi=180);fig.savefig(OUT/'coordinate_profiles.pdf');plt.close(fig)
    print('CELL_SUMMARY_COMPLETE',flush=True)

if __name__=='__main__':main()
