"""Recompute paired, descriptive comparisons from archived Hao blood analyses.

Run with Python 3.10+ and NumPy, in the report directory. Add --figure to draw
the main figure with Matplotlib. Does not train any model or require cell data.
All inputs are aggregated replay records, so a new intervention would require
the original fit files. Donor rates average seeds first. No p-values treat
shared donors or repeated fits as independent. The matched comparison uses
only seed 0, the only sample with the linear model and its own PCA reference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ARMS = ('high', 'low', 'weighted')  # count / loss share: 500/5%, 50/0.5%, 50/5%
KEYS = [(f, s, a) for f in range(4) for s in range(3) for a in ARMS]
HASH = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def paired(x, y):
    delta = np.subtract(y, x)
    return dict(n=len(delta), mean=float(delta.mean()), up=int(sum(delta > 0)),
                down=int(sum(delta < 0)), differences=delta.tolist())


def analyze(root):
    hashes, sources = {}, {}

    def load(name):
        p = root / name
        hashes[name] = HASH(p)
        return json.loads(p.read_text())

    def replay(key, script):
        data = load('generated/' + key + '_results.json')
        assert HASH(root / script) == data['script_sha256'], script
        hashes[script] = data['script_sha256']
        for path, sha in data['source_sha256'].items():
            assert sources.setdefault(path, sha) == sha, path
        assert sum(k.endswith('selected.pt') and '/relu_' in k
                   for k in data['source_sha256']) == 36
        return data['rows']

    def index(rows):
        rows = [r for r in rows if r['setting'] == 'frequency']
        result = {(r['fold'], r['seed'], r['condition']): r for r in rows}
        assert len(rows) == 36 and set(result) == set(KEYS)
        return result

    activ = index(replay('activation', 'trace_units.py'))
    cases = index(replay('case', 'inspect_case.py'))
    directions = replay('direction', 'probe_directions.py')
    predictions = replay('paired', 'paired_outcomes.py')
    probes = {(r['fold'], r['seed'], r['condition'], r['donor']): r for r in directions}
    assert len(probes) == len(directions) == 72
    ids = sorted({(r['fold'], r['donor']) for r in directions})
    assert len(ids) == len(set(d for _, d in ids)) == 8
    for f, d in ids:
        assert len({(probes[f,s,a,d]['n'], probes[f,s,a,d]['positive'])
                    for s in range(3) for a in ARMS}) == 1
    for r in predictions:
        for a in ARMS:
            fit = [p for p in directions if (p['fold'], p['seed'], p['condition']) ==
                   (r['fold'], r['seed'], a)]
            assert len(fit) == 2
            np.testing.assert_allclose(sorted(p['ap']['archived'] for p in fit),
                                       sorted(r['details'][a]['logistic']['ap']), atol=1e-7)

    # Compare group mean activations on the training-selected coordinate within
    # each fit. A positive gap is in the training direction. The index can change.
    unit_rows = []
    for key in KEYS:
        r, case = activ[key], cases[key]
        g = np.asarray(r['train_gap'])
        j = r['top_contrast']
        assert len(g) == 50 and j == np.argmax(abs(g))
        diff = np.subtract(r['test_target'], r['test_other'])
        x = r['example']
        v = np.array(r['trdc_weights'])
        c = v * x['activation']
        np.testing.assert_allclose(c, x['contributions'])
        np.testing.assert_allclose(c.sum() + x['bias'], case['pre'], atol=1e-8)
        np.testing.assert_allclose(sum(case['centered'].values()), case['pre'], atol=1e-8)
        np.testing.assert_allclose(case['pre'] - c + v * case['mean'], case['ablate'], atol=1e-8)
        np.testing.assert_allclose(r['aligned_share'], 1, atol=1e-10)
        assert r['rotation_max_error'] < 1e-9
        # Check independently that one rotated coordinate suffices for TRDC.
        u = v / np.linalg.norm(v)
        np.testing.assert_allclose((u @ x['activation']) * np.linalg.norm(v) + x['bias'],
                                   case['pre'], atol=1e-8)
        unit_rows.append(dict(fold=key[0], seed=key[1], arm=key[2],
            coordinate_one_based=j+1, test_gap=float(np.sign(g[j])*diff[j]),
            largest_fraction=r['original_max_share'], rotation_error=r['rotation_max_error'],
            measured=x['measured'], pre=case['pre'], prediction=x['output'],
            decomposition=case['centered'], identified=case['classification']))
    gaps = np.array([r['test_gap'] for r in unit_rows]).reshape(12,3)
    example = [r for r in unit_rows if r['fold']==0 and r['seed']==1]
    assert len({r['measured'] for r in example}) == 1
    latent = dict(rows=unit_rows, mean_gap=gaps.mean(0).tolist(),
                  rarity=paired(gaps[:,0],gaps[:,1]), weighting=paired(gaps[:,1],gaps[:,2]),
                  max_rotation_error=max(r['rotation_error'] for r in unit_rows),
                  example=example)

    # The 32 random spans are controls for the fixed probe only.
    for p in directions:
        assert len(p['random_ap']) == 32
        assert abs(p['ap']['intact'] - p['ap']['archived']) < 1e-4
        p['ap']['random_span'] = float(np.mean(p['random_ap']))
    results = {}
    for key in directions[0]['ap']:
        x = np.array([[np.mean([probes[f,s,a,d]['ap'][key] for s in range(3)])
                       for a in ARMS] for f,d in ids])
        results[key] = dict(donors=x.tolist(), means=x.mean(0).tolist(),
                            rarity=paired(x[:,0],x[:,1]), weighting=paired(x[:,1],x[:,2]))
    for key, rec in results.items():
        intact = results['refit_intact' if key.startswith('refit') else 'intact']
        rec['gain_reduction'] = paired(rec['weighting']['differences'],
                                       intact['weighting']['differences'])

    # Pair the same samples, weights, test donors and width. Rates and stopping
    # epochs are validation-selected separately for each trained architecture.
    fits = {(f['fold'], r['seed'], r['condition'], r['arch']): r
            for f in load('checks/counter_results.json')['folds'] for r in f['fits']}
    assert len(fits) == 60
    for f,s,a in KEYS:
        fit = fits[f,s,a,'relu']
        assert set(fit['fisher_all']) == set(activ[f,s,a]['by_donor'])
        assert set(fit['fisher_all']) == {d for ff,d in ids if ff==f}
    models = {}
    for arch in ('relu','linear','pca','relu_all_seeds'):
        name = arch.split('_')[0]
        seeds = range(3) if arch == 'relu_all_seeds' else [0]
        models[arch] = {}
        for a in ARMS:
            ap = [float(np.mean([fits[f,s,a,name]['fisher_all'][d]['ap']
                                  for s in seeds])) for f,d in ids]
            fs = [fits[f,s,a,name] for f in range(4) for s in seeds]
            models[arch][a] = dict(fisher_ap=float(np.mean(ap)), donors=ap,
                fisher_d2=float(np.mean([x['d2'] for fit in fs for x in fit['fisher_all'].values()])),
                trdc_leverage=float(np.mean([fit['marker_leverage'][2] for fit in fs])),
                all_mse=float(np.mean([fit['test_mse_all_genes'] for fit in fs])),
                panel_mse=float(np.mean([fit['test_mse_panel_gdT'] for fit in fs])),
                panel_mse_folds=[float(np.mean([fits[f,s,a,name]['test_mse_panel_gdT']
                                               for s in seeds])) for f in range(4)])
    for arch in ('linear','pca'):
        for a in ARMS:
            baseline, relu = models[arch][a], models['relu'][a]
            baseline['relu_advantage'] = paired(baseline['donors'],relu['donors'])
            baseline['relu_panel_mse_change'] = paired(baseline['panel_mse_folds'],relu['panel_mse_folds'])
    toy = load('checks/toy_results.json')
    for rec in toy.values():
        np.testing.assert_allclose(rec['relu_over_pca'],rec['relu_test_mse']/rec['pca_test_mse'])
    # Pair the same target groups within a fold and seed across training arms.
    # A projection onto the row space is unchanged under a hidden-axis rotation.
    matched = load('checks/matched_results.json')
    hashes['checks/matched_profiles.py'] = HASH(root/'checks/matched_profiles.py')
    assert hashes['checks/matched_profiles.py']==matched['script_sha256']
    for name,sha in matched['source_sha256'].items():
        if name in sources:
            assert sources[name]==sha
    sample = [row for row in matched['rows'] if row['arch']=='relu']
    assert len(sample)==12 and {(r['fold'],r['seed']) for r in sample}=={(f,s) for f,s,a in KEYS}
    retention = {}
    for a in ARMS:
        groups=[r['arms'][a]['groups'] for r in sample]
        assert all(g['kept']['n']==50 and g['omitted']['n']==450 for g in groups)
        assert sum(g['test']['n'] for g in groups)==3649*3
        retention[a]={k:float(np.mean([g[k]['profile'] for g in groups]))
                      for k in ('kept','omitted','test')}
    return dict(arm_order=ARMS, donor_order=ids, latent=latent, ablation=results,
                models=models, toy=toy, retention=retention, source_sha256=hashes)


def plot(report, path):
    """Show which profiles weighting favored alongside the marker intervention."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.size':8, 'pdf.fonttype':42, 'font.family':'DejaVu Sans',
                                 'axes.linewidth':0.55, 'axes.edgecolor':'#56616b'})
    fig=plt.figure(figsize=(5.52,1.57))
    ax=fig.add_axes([.025,.235,.421,.58])
    bx=fig.add_axes([.54,.235,.355,.58])
    fig.text(.024,.866,'A   Profile retained after weighting',size=8.55,weight='bold')
    fig.text(.513,.866,'B   Logistic average precision',size=8.55,weight='bold')
    ax.set_xlim(-23,46)
    ax.set_ylim(-.55,2.55)
    ax.set_axis_off()
    for y,(key,label) in enumerate([('test','New donors'),('omitted','450 omitted'),('kept','50 fitted')]):
        v=100*report['retention']['weighted'][key]
        ax.barh(y,40,color='#edf2f5',height=.45,zorder=1)
        ax.barh(y,v,color='#135273' if key=='kept' else '#227c79',height=.45,zorder=2)
        ax.text(-1.5,y,label,va='center',ha='right',fontsize=7.5)
        ax.text(v+1.3,y,f'{v:.1f}%',va='center',ha='left',fontsize=7.55,
                color='#123b53',weight='bold' if key=='kept' else 'normal')
    ax.plot([0,40],[-.55,-.55],color='#718393',lw=.55,clip_on=False)
    for k in (0,10,20,30,40):
        ax.text(k,-.72,f'{k}%',va='top',ha='center',fontsize=7,color='#475865')
    x=np.arange(3)
    bx.set_xticks(x,['500 cells\n5% loss','50 cells\n0.5% loss','50 cells\n5% loss'])
    bx.tick_params(axis='both',length=0,pad=3,labelsize=7.25)
    bx.set_axisbelow(True)
    bx.grid(axis='y',color='#dbe1e5',linewidth=.55)
    bx.spines[['left','top','right']].set_visible(False)
    bx.set_xlim(-.2,2.22)
    bx.set_ylim(0,.72)
    bx.set_yticks([0,.2,.4,.6])
    for metric, label, color, style in [
        ('intact','Intact','#154867','o-'), ('marker_inputs','Inputs\nremoved','#a54200','s--'),
        ('marker_span','Span\nremoved','#6a408c','^:')]:
        values=report['ablation'][metric]['means']
        bx.plot(x, values, style, lw=1.55, ms=4, color=color)
        bx.text(2.11,values[-1],label,ha='left',va='center',fontsize=7.25,
                color=color,linespacing=1.0)
    fig.savefig(path,metadata={'CreationDate':None,'Title':'Blood profile retention and marker removal'})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--figure',type=Path)
    args = parser.parse_args()
    report = analyze(args.root)
    target = args.out or args.root/'generated/marker_direction_comparison.json'
    target.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.figure:
        plot(report,args.figure)
