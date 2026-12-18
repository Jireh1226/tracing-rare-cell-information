"""Aggregate checkpoint diagnostics after all replay audits pass."""
from pathlib import Path
import json, csv, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
rows=[]; audits=[]
for f in range(4):
    d=HERE/f'output/fold{f}'
    a=json.loads((d/'AUDIT.json').read_text());assert a['status']=='passed',a
    audits.append(a);rows.extend(json.loads((d/'TRAJECTORY.json').read_text()))
summary=[]
for gene in ['TRGV9','TRDV2','TRDC']:
    for cond in ['low','weighted']:
        for ep in sorted({r['epoch'] for r in rows}):
            rs=[r for r in rows if r['gene']==gene and r['condition']==cond and r['epoch']==ep]
            assert len(rs)==4
            out={'gene':gene,'condition':cond,'epoch':ep}
            for k in ['norm','dimensionality','max_abs_cosine_other']:
                out[k]=st.mean(r[k] for r in rs)
            for name in ['fitted_target','unseen_fitting_target','validation_target','test_target']:
                for k in ['mse','zero_fraction','own_mean','other_mean','bias','own_variance','context_variance','own_context_covariance']:
                    out[name+'_'+k]=st.mean(st.mean(d[k] for d in r['groups'][name]) for r in rs)
            out['fold_values']=rs
            summary.append(out)
report={'status':'all_eight_replays_matched','averaging':'equal folds then equal donors within group; no new intervals',
        'max_relative_weight_difference':max(x['weight_relative_difference'] for a in audits for x in a['replays']),
        'max_original_metric_difference':max(v['abs_difference'] for a in audits for x in a['replays'] for v in x['old_metric_replay']),
        'total_checkpoint_files':4*2*14,'rows':summary}
(HERE/'SUMMARY.json').write_text(json.dumps(report,indent=2)+'\n')
keys=[k for k in summary[0] if k!='fold_values']
with (HERE/'TRAJECTORY.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows({k:r[k] for k in keys} for r in summary)
fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
colors={'low':'#3b5b92','weighted':'#b55524'}
for cond in ['low','weighted']:
    rs=[r for r in summary if r['gene']=='TRDC' and r['condition']==cond];ep=[r['epoch'] for r in rs]
    label='Uniform loss' if cond=='low' else 'Weighted loss';c=colors[cond]
    axs[0,0].plot(ep,[r['norm'] for r in rs],label=label,color=c)
    axs[0,1].plot(ep,[r['max_abs_cosine_other'] for r in rs],label=label,color=c)
    for group,style in [('fitted_target','--'),('test_target','-')]:
        axs[1,1].plot(ep,[r[group+'_mse'] for r in rs],color=c,linestyle=style,label=label+(' fitted' if group=='fitted_target' else ' held out'))
rs=[r for r in summary if r['gene']=='TRDC' and r['condition']=='weighted'];ep=[r['epoch'] for r in rs]
for key,label,c in [('own_mean','Own input','#3b5b92'),('other_mean','Other genes','#b55524'),('bias','Bias','#666666')]:
    axs[1,0].plot(ep,[r['test_target_'+key] for r in rs],label=label,color=c)
axs[1,0].axhline(0,color='black',linewidth=.6)
titles=['TRDC input direction strengthens','Its direction overlaps other genes','Weighted decoder contributions before ReLU','TRDC reconstruction on fitted and held-out cells']
ys=['Encoder column norm','Maximum absolute cosine','Mean preactivation contribution','TRDC mean squared error']
for ax,title,y in zip(axs.flat,titles,ys):
    ax.set_title(title,fontsize=10);ax.set_xlabel('Training epoch');ax.set_ylabel(y);ax.legend(fontsize=8)
    ax.set_xscale('symlog',linthresh=5);ax.set_xticks([0,1,5,20,100,400],labels=['0','1','5','20','100','400'])
    ax.set_xlim(0,410)
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('TRDC training trajectories in Hao: means across four folds',fontsize=12)
fig.savefig(HERE/'TRDC_TRAINING_DYNAMICS.png',dpi=170)
fig.savefig(HERE/'TRDC_TRAINING_DYNAMICS.pdf')
plt.close(fig)
print('AUDIT',report['status'],report['max_relative_weight_difference'],report['max_original_metric_difference'])
for r in summary:
    if r['gene']=='TRDC' and r['epoch'] in [0,1,5,20,100,400]:
        print(r['condition'],r['epoch'],{k:round(r[k],4) for k in ['norm','max_abs_cosine_other','test_target_own_mean','test_target_other_mean','test_target_bias','test_target_zero_fraction','fitted_target_mse','test_target_mse']})
