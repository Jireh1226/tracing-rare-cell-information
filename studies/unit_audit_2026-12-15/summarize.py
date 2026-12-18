"""Audit and summarize the three CPU replays. Python 3.10+, NumPy.
The optional argument is the directory of the submitted LaTeX project.
No donor or cell identifiers are written to the interactive evidence page.
"""
from pathlib import Path
from statistics import mean
import sys, json, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
report=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT.parent/'final_report_2026-12-05_flow_revised'
def read(p):
    return json.loads(p.read_text())
records=read(ROOT/'units.json')
replays=[records,read(ROOT/'entropy.json'),read(ROOT/'sensitivity.json')]
sources={}
for data,script in zip(replays,('unit_audit.py','entropy_check.py','sensitivity.py')):
    for name,sha in data['sha256'].items():
        assert sources.setdefault(name,sha)==sha
    assert next(v for k,v in data['sha256'].items() if k.endswith('/'+script)) == hashlib.sha256((ROOT/script).read_bytes()).hexdigest()
old={}
for name in ('activation','case','paired','direction'):
    old.update(read(report/'generated'/(name+'_results.json'))['source_sha256'])
common=set(old)&set(sources)
assert len(common)>200 and all(sources[k]==old[k] for k in common)
rows=records['rows']
assert len(rows)==96
triplets={ (r['model'],r['arm'],r['fold'],r['seed'],r['donor']):r for r in rows}
assert len(triplets)==len(rows)
arms=['high','low','weighted']
targets=['gdT','CD8 TEM','MAIT']
D=read(report/'generated/direction_results.json')['rows']
for r in D:
    a=triplets['relu',r['condition'],r['fold'],r['seed'],r['donor']]['ap']['gdT']['ap']
    assert abs(a-r['ap']['intact'])<1e-7
assert max(r['probability_error'] for r in rows)<1e-4
assert max(max(r['rotation_errors']) for r in rows)<1e-8
result={'source_hashes_checked':len(common),'max_probability_error':max(r['probability_error'] for r in rows),
        'max_rotation_error':max(max(r['rotation_errors']) for r in rows),'conditions':{},'dictionaries':[]}
table=[]
viewer=[]
for arch,ns in [('relu',3),('linear',1)]:
    for arm in arms:
        rr=sorted([r for r in rows if r['arm']==arm and r['model']==arch],key=lambda r:(r['fold'],r['seed'],r['donor']))
        pairs=[rr[i:i+2] for i in range(0,len(rr),2)]
        assert len(pairs)==4*ns
        for a,b in pairs:
            assert (a['fold'],a['seed'])==(b['fold'],b['seed']) and a['donor']!=b['donor']
        for seed in range(ns):
            rs=[r for r in rr if r['seed']==seed]
            assert len(set(r['donor'] for r in rs))==8
            assert sum(r['counts']['gdT'] for r in rs)==3649
        def rates(field,g):
            return np.asarray([[r['rates'][field][g] for r in pair] for pair in pairs])
        def drops(g):
            return np.asarray([[r['ap'][g]['drop'] for r in pair] for pair in pairs])
        g,c,m=(rates('relu',g) for g in targets)
        # Expected number on for two independent cells from distinct groups,
        # sampled from one held-out donor. Uses all cross-group pairs exactly.
        agg=dict(fits=len(pairs),mean_on_gd=float(g.sum(-1).mean()),mean_on_cd8=float(c.sum(-1).mean()),
             shared_pair_gd_cd8=float((g*c).sum(-1).mean()),shared_pair_gd_mait=float((g*m).sum(-1).mean()),
             avg_AP={k:mean(r['ap'][k]['ap'] for r in rr) for k in ('gdT','MAIT','MLP')},
             count_sensitivity={},ablation_sensitivity={})
        for t in [.25,.5,.75]:
            n=((g>t)&(c>t)).all(1).sum(-1)
            agg['count_sensitivity'][str(t)]=dict(nfits_any=int((n>0).sum()),mean_units=float(n.mean()),units=n.tolist())
        shared=(g>.5)&(c>.5)
        agg['mean_shared_both_donors']=float(shared.all(1).sum(1).mean())
        dmlp=drops('MLP')
        dg,dm=drops('gdT'),drops('MAIT')
        for t in [.001,.005,.01,.02]:
            # Require both test donors independently. These are descriptive cutoffs.
            j,k=(dg>t).all(1),(dm>t).all(1)
            n=(j&k).sum(1)
            h=((dmlp>t)&shared).all(1).sum(1)
            agg['ablation_sensitivity'][str(t)]=dict(nfits_shared_input=int((n>0).sum()),
                nfits_shared_classifier=int((h>0).sum()),input_units=n.tolist(),classifier_units=h.tolist(),
                mean_coordinate_intersection=float(n.mean()),
                mean_uniform_index_reference=float((j.sum(1)*k.sum(1)/50).mean()))
        result['conditions'][arch+'_'+arm]=agg
        for pair in pairs:
            strip=[]
            for r in pair:
                strip.append({k:r[k] for k in ('counts','ap','rates','signed_mean')})
            viewer.append(dict(model=arch,arm=arm,fold=pair[0]['fold']+1,seed=pair[0]['seed'],donors=strip))
        print(arch,arm,'on/shared pair/majority',*[round(agg[k],3) for k in ['mean_on_gd','shared_pair_gd_cd8','mean_shared_both_donors']],
              'AP', [round(x,3) for x in agg['avg_AP'].values()])
for data in replays[1:]:
    fits=data['fits']
    for r in fits:
        p=np.asarray(r['activation_mass'])
        assert len(p)==r['width'] and np.all(p>=0)
        p=p[p>0]/p.sum()
        assert abs(float(np.exp(-(p*np.log(p)).sum()))-r['F'])<1e-7
        assert abs(r['F']/50-r['ratio'])<1e-10
    for width in sorted({r['width'] for r in fits}):
        def category(r):
            return r['tag'][2:] if r['tag'][0].isdigit() else r['tag']
        for name in sorted({category(r) for r in fits if r['width']==width}):
            subset=[r for r in fits if category(r)==name and r['width']==width]
            assert len(subset)==(12 if '_' in name else 3)
            n=[r['F'] for r in subset]
            result['dictionaries'].append(dict(tag=name,width=width,penalty=subset[0]['penalty'],fits=len(subset),
                F=mean(n),folds=np.array(n).reshape(-1,3).mean(1).tolist(),fraction=mean(r['variance_recovered'] for r in subset),
                active=mean(r['active'] for r in subset)))
assert len(result['dictionaries'])==21
# Original 40-seed marrow replication. Compare within each fold, then average
# the three fold differences per seed. Intervals describe optimization/sampling
# variation conditional on these donors. They are not population intervals.
import csv
marrow=read(ROOT/'marrow.json')
assert marrow['script_sha']==hashlib.sha256((ROOT/'marrow.py').read_bytes()).hexdigest()
mr={(v['arm'],v['seed'],v['fold']):v for v in marrow['rows']}
assert len(mr)==len(marrow['rows'])==360
reference={int(v['seed']):v for v in csv.DictReader((report/'generated/geometry_by_seed.csv').read_text().splitlines())}
assert len(reference)==40
mm={'groups':{},'thresholds':{}}
for arm in arms:
    scores=[]
    for seed in sorted(reference):
        runs=[mr[arm,seed,fold] for fold in range(3)]
        np.testing.assert_allclose(mean(v['A'] for v in runs),float(reference[seed]['A_'+arm]),atol=1e-10)
        ds=[d for v in runs for d in v['donors']]
        assert len(ds)==8
        if arm!='weighted':
            np.testing.assert_allclose(mean(d['ap'] for d in ds),float(reference[seed]['MLP_AP_'+arm]),atol=1e-10)
            scores.extend(ds)
    if scores:
        mm['groups'][arm]=dict(AP=mean(d['ap'] for d in scores),common=mean(d['shared'] for d in scores),
              cdc_on=mean(d['on'][0] for d in scores),precursor_on=mean(d['on'][1] for d in scores))
def interval(delta):
    m=float(np.mean(delta))
    h=2.02269092*float(np.std(delta,ddof=1))/np.sqrt(40)
    return [m,float(m-h),float(m+h)]
for cut in [0,.001,.01,.05,.10]:
    means=[]
    scan={}
    for arm in arms:
        k=[]
        for seed in sorted(reference):
            for fold in range(3):
                v=mr[arm,seed,fold]
                loss=np.array([[d[name]['lost'] for name in ('cdc','precursor')] for d in v['donors']])
                assert loss.shape[1:]==(2,8)
                k.append(int((loss.min(axis=(0,1))>cut).sum()))
        scan[arm]={'mean':mean(k),'positive':sum(i>0 for i in k)}
        means.append(np.array(k).reshape(40,3).mean(1))
    scan['rarity']=interval(means[1]-means[0])
    scan['weighting']=interval(means[2]-means[1])
    mm['thresholds'][str(cut)]=scan
result['marrow']=mm
(ROOT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
for r in result['dictionaries']:
    print(r['tag'],r['width'],r['penalty'],round(r['F'],2),round(r['fraction'],3))
if (ROOT/'view.template').exists():
    template=(ROOT/'view.template').read_text()
    def compact(x):
        if type(x) is float:return round(x,7)
        if type(x) is list:return [compact(y) for y in x]
        if type(x) is dict:return {k:compact(v) for k,v in x.items()}
        return x
    (ROOT/'unit_evidence.html').write_text(template.replace('__DATA__',json.dumps(compact(viewer),separators=(',',':'))).replace('__STATS__',json.dumps(result)))
