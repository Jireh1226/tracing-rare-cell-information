"""Paired, seed-conditional summaries and figures from saved analysis only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from build_raw_cache import ROOT,save_json,sha256


def interval(values):
    values = np.asarray(values,dtype=float)
    if len(values)!=5 or not np.isfinite(values).all():
        raise ValueError('Need five complete finite paired seed summaries')
    mean = float(values.mean())
    half = float(t.ppf(.975,4)*values.std(ddof=1)/np.sqrt(5))
    return {'mean':mean,'low':mean-half,'high':mean+half,'seeds':values.tolist()}


def verdict(ci,positive=True):
    if positive:
        return 'supported' if ci['low']>0 else 'contradicted' if ci['high']<0 else 'unresolved'
    return 'supported' if ci['high']<0 else 'contradicted' if ci['low']>0 else 'unresolved'


def main():
    assert Path.cwd().resolve()==ROOT
    out = ROOT/'results/analysis_v1'
    source = out/'RESULTS.json'
    results = json.loads(source.read_text())
    assert results['status']=='complete'
    records = results['records']
    rows = []
    donor_rows = []
    for model,role in [('relu','primary'),('relu','sensitivity'),('linear','primary')]:
        for seed in range(5):
            for condition in ['high','low','weighted']:
                selected = [r for r in records if (r['model'],r['width_role'],r['seed'],r['condition'])==(model,role,seed,condition)]
                assert len(selected)==3
                donor_values = []
                for record in selected:
                    for donor,value in record['donors'].items():
                        e = value['errors']['target']
                        q = value['identification']['mlp']
                        drow = {'model':model,'width_role':role,'seed':seed,'condition':condition,'donor':donor,
                                'marker_mse':e['marker_mse'],'mean_predictor_mse':e['mean_predictor_mse'],
                                'retention_score':e['retention_score'],'MLP_AP':q['AP'],'AP_minus_shuffle':q['AP_minus_shuffle'],
                                'shuffle_AP':q['shuffle_mean_AP'],'linear_AP':value['identification']['linear']['AP']}
                        for group,contrast in value['cross_terms'].items():
                            for kind in ['removed_minus_intact_mse','mean_replaced_minus_intact_mse']:
                                drow[f'{group}_{kind}'] = contrast['target'][kind]/e['mean_predictor_mse']
                        donor_values.append(drow)
                        donor_rows.append(drow)
                assert len(donor_values)==8
                row = {'model':model,'width_role':role,'seed':seed,'condition':condition,
                       'A':float(np.mean([r['geometry']['A'] for r in selected]))}
                for key in donor_values[0]:
                    if key not in {'model','width_role','seed','condition','donor'}:
                        row[key] = float(np.mean([d[key] for d in donor_values]))
                rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/'seed_summaries.csv',index=False)
    pd.DataFrame(donor_rows).to_csv(out/'donor_summaries.csv',index=False)
    summaries = {}
    for role in ['primary','sensitivity']:
        sub = frame[(frame.model=='relu')&(frame.width_role==role)]
        groups = {c:sub[sub.condition==c].sort_values('seed') for c in ['high','low','weighted']}
        CA = interval(groups['low'].A.to_numpy()-groups['high'].A.to_numpy())
        Cw = interval(groups['weighted'].A.to_numpy()-groups['low'].A.to_numpy())
        retention = {c:{m:interval(groups[c][m]) for m in ['retention_score','AP_minus_shuffle']} for c in ['high','low']}
        checks = [verdict(CA,False)]+[verdict(ci) for measures in retention.values() for ci in measures.values()]
        joint = 'supported' if all(v=='supported' for v in checks) else 'contradicted' if any(v=='contradicted' for v in checks) else 'unresolved'
        summaries[role] = {'C_A':CA,'C_w':Cw,'retention':retention,
                           'H1_statistical_joint_verdict':joint,'H2_directional_verdict':verdict(Cw),
                           'practical_size_sensitivity':{c:{'expression_above_5pct':verdict(interval(groups[c].retention_score-.05)),
                                                            'AP_gain_above_002':verdict(interval(groups[c].AP_minus_shuffle-.02))} for c in ['high','low']}}
    save_json(out/'SUMMARY.json',{'scope':'conditional on eight donors and selected widths; no claim of biological superposition proof',
                                'hypotheses':summaries,'source_sha256':sha256(source)})
    fig,axes = plt.subplots(2,3,figsize=(11,6.5),constrained_layout=True)
    conditions = ['high','low','weighted']
    labels = ['5%','0.5%','0.5% weighted']
    metrics = [('A','Marker dimensionality A'),('marker_mse','Target-marker MSE'),('MLP_AP','cDC2 vs Pre-cDC AP')]
    for ri,role in enumerate(['primary','sensitivity']):
        subset = frame[(frame.model=='relu')&(frame.width_role==role)]
        for ci,(metric,label) in enumerate(metrics):
            intervals = [interval(subset[subset.condition==c][metric]) for c in conditions]
            center = [c['mean'] for c in intervals]
            half = [c['high']-c['mean'] for c in intervals]
            ax = axes[ri,ci]
            ax.errorbar(range(3),center,yerr=half,fmt='o-',color='#285a83',capsize=3)
            ax.set_xticks(range(3),labels,rotation=12)
            ax.set_title(f'{role.capitalize()} width: {label}',fontsize=10)
            if metric in ['marker_mse','MLP_AP']:
                reference = 'mean_predictor_mse' if metric=='marker_mse' else 'shuffle_AP'
                values = [subset[subset.condition==c][reference].mean() for c in conditions]
                ax.plot(range(3),values,':',color='#666666',label='Mean prediction' if metric=='marker_mse' else 'Shuffled labels')
                ax.legend(fontsize=8)
            ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'main_figure.pdf')
    fig.savefig(out/'main_figure.png',dpi=180)
    plt.close(fig)
    lines = ['# Rare-cell execution results','',
             'Five paired seeds; intervals are conditional on the eight observed donors. '
             'Geometry averages folds equally; reconstruction and AP average test donors equally.','']
    for role,summary in summaries.items():
        lines += [f'## {role.capitalize()} width','',
                  f"H1 joint statistical reading: **{summary['H1_statistical_joint_verdict']}**. "
                  f"H2: **{summary['H2_directional_verdict']}**.",'']
        for key in ['C_A','C_w']:
            ci = summary[key]
            lines.append(f"- {key}: {ci['mean']:.6g} [{ci['low']:.6g}, {ci['high']:.6g}].")
        lines += ['', 'Retained signal and overlapping directions do not establish independent biological programs. '
                  'Use the gene norms, input correlations, decoder interventions, trained linear baseline '
                  'and PCA optimization gaps to assess pooling or neglect alternatives.','']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summaries),flush=True)


if __name__=='__main__':
    main()
