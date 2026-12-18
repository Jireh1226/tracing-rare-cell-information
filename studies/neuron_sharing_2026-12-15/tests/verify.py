"""Run with Python and NumPy after copying aggregate results from Jarvis."""
from pathlib import Path
import hashlib,json,csv
import numpy as np
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256((root/p).read_bytes()).hexdigest()
observed=json.loads((root/'observed.json').read_text())
control=json.loads((root/'capacity.json').read_text())
assert observed['script']==sha('score.py') and observed['design']==sha('design.md')
assert control['code']==sha('capacity.py')
arms=['high','low','weighted']
def key(r):return tuple(r[k] for k in ['model','epoch','donor','seed','arm'])
rows={key(r):r for r in observed['rows']}
assert len(rows)==480
def getblock(model,epoch):
    return [rows[model,epoch,d,s,a] for d in range(8) for s in range(10000,10005) for a in arms]
def contrast(v):
    x=np.array(v,dtype=float).reshape(8,5,3)
    def fmt(v):return np.round(v,6).tolist()
    assert np.isfinite(x).all()
    result={'means':fmt(x.mean((0,1)))}
    for i,name in enumerate(['rarity','weighting']):
        delta=x[:,:,i+1]-x[:,:,i]
        fd=np.stack([part.mean(0) for part in np.split(delta,[3,5])])
        result[name]=dict(change=fmt(delta.mean()),fold=fmt(fd.mean(1)),donor=fmt(delta.mean(1)),seed=fmt(delta.mean(0)),
                         n_positive_rarity_or_negative_weighting_donors=int(((1-2*i)*delta.mean(1)>0).sum()),
                         n_positive_rarity_or_negative_weighting_pairs=int(((1-2*i)*delta>0).sum()))
    return result
outs={}
subjects={}
for name,e in [('hidden',100),('original',100),('hidden',25),('hidden',50)]:
    group=getblock(name,e)
    assert len({r['fit'] for r in group})==45
    for r in group:
        a,b=r['target'],r['precursor']
        assert r['fold']==np.searchsorted([3,5],r['donor'],side='right')
        assert subjects.setdefault(r['donor'],(a['n'],b['n']))==(a['n'],b['n'])
        assert np.isclose(r['prevalence'],a['n']/(a['n']+b['n']))
        for mode in ['mean','zero']:
            x,y=[np.maximum(0,p[mode]) for p in [a,b]]
            if x.sum()*y.sum()==0:
                assert r[mode] is None
                continue
            x/=x.sum()
            y/=y.sum()
            assert np.isclose(1-abs(x-y).sum()/2,r[mode])
            assert np.isclose(np.mean([np.minimum(x,np.roll(y,j)).sum() for j in range(8)]),r[mode+'_random'])
            r[mode+'_excess']=r[mode]-r[mode+'_random']
        if name=='hidden':
            assert np.isclose(np.dot(a['rates'],b['rates']),r['coactive'])
            r['excess_on']=r['coactive']-r['random_on']
        aa,bb=[np.array(p['mean'])/p['ref'] for p in [a,b]]
        r['n1']=int((np.minimum(aa,bb)>.01).sum())
        r['abscommon']=np.maximum(0,np.minimum(aa,bb)).sum()
        for j,p in enumerate((a,b)):
            r[f'skill{j}']=1-p['intact']/p['ref']
            r[f'damage{j}']=np.maximum(p['mean'],0).sum()/p['ref']
    metrics='mean mean_random mean_excess zero zero_random zero_excess n1 abscommon damage0 damage1 skill0 skill1 ap expression pca prevalence'.split()
    if name=='hidden':metrics.extend('coactive on_c on_p random_on excess_on dead always'.split())
    out={}
    for k in metrics:
        v=[r.get(k) for r in group]
        if None in v:out[k]={'missing':v.count(None)}
        else:out[k]=contrast(v)
    outs[name+str(e)]=out
assert np.sum(list(subjects.values()),axis=0).tolist()==[2580,1771]
obs={r['fit']+str(r['donor']):r for r in control['observed']}
assert len(obs)==120
cap=[obs[r['fit']+str(r['donor'])] for r in getblock('hidden',100)]
outs['limit']={k:contrast([r[k] for r in cap]) for k in ('skill','linear_limit','margin')}
outs['limit']['above']=int(sum(r['margin']>0 for r in cap))
outs['toy']={}
for n in [8,24]:
    selected=[r for r in control['artificial'] if r['sources']==n]
    assert len(selected)==5
    outs['toy'][n]={k:[round(v,5) for v in (min(a),np.mean(a),max(a))] for k in
                  ['skill','linear_limit','margin','overlap','n_above_half','ndefined']
                  if (a:=[r[k] for r in selected if r[k] is not None])}
outs['donors']=subjects
outs['checksums']={f:sha(f) for f in ['design.md','fit.py','score.py','capacity.py','observed.json','capacity.json']}
for k,v in outs['hidden100'].items():
    if 'missing' in v:print(k,v)
    else:print(k,np.round(v['means'],4),np.round(v['rarity']['fold'],4),np.round(v['weighting']['fold'],4))
print('toys',outs['toy'])
print('actual limit',outs['limit']['above'],outs['limit']['skill']['means'],outs['limit']['linear_limit']['means'])
for model in ['hidden','original']:
    counts={}
    for method in ['calls','full_calls','pca_calls']:
        entries=[]
        for arm in arms:
            miss,fp=[],[]
            for seed in range(10000,10005):
                tests=[rows[model,100,d,seed,arm][method] for d in range(8)]
                assert all(r['vfp']*100<=r['vn'] for r in tests)
                miss.append(sum(r['miss'] for r in tests))
                fp.append(sum(r['fp'] for r in tests))
            entries.append(dict(arm=arm,miss=miss,fp=fp,fpr=np.round(np.array(fp)/1771*100,3).tolist()))
        counts[method]=entries
    outs[model+'100']['threshold']=counts
print(json.dumps(outs['hidden100']['threshold']))
extra=json.loads((root/'extra.json').read_text())
assert extra['data']==sha('observed.json') and extra['script']==sha('check_neurons.py')
ext={(r['donor'],r['seed'],r['arm']):r for r in extra['rows']}
assert len(ext)==120
o={}
for k in 'matched_top test_matched_top c_own c_other p_own p_other effective_c effective_p max_c max_p apdrop trainmatch_c trainmatch_p fixedref'.split():
    v=contrast([ext[r['donor'],r['seed'],r['arm']][k] for r in getblock('hidden',100)])
    o[k]=v
    print(k,np.round(v['means'],4),np.round(v['rarity']['fold'],4),np.round(v['weighting']['fold'],4))
print('Distinct picks across fits',sum(ext[d,s,a]['matched_top']==0 for d in [0,3,5] for s in range(10000,10005) for a in arms))
outs['after']=o
outs['checksums'].update({n:sha(n) for n in ['extra.json','check_neurons.py']})
receipts=json.loads((root/'receipts.json').read_text())
lookup={(fit['fold'],fit['seed'],fit['arm']):fit for fit in receipts}
assert len(lookup)==len(receipts)==45
for r in rows.values():
    fit=lookup[r['fold'],r['seed'],r['arm']]
    assert fit['source']==sha('fit.py') and fit['design']==sha('design.md') and fit['sample_sha']==r['sample']
    if r['model']=='hidden':
        assert fit['metrics'][str(r['epoch'])]['sha']==r['fit']
for k,t in ext.items():
    r=rows['hidden',100,*k]
    i,j=t['pick_target'],t['pick_precursor']
    c=np.maximum(r['target']['mean'],0)
    assert np.isclose(c[i]/c.sum(),t['c_own']) and np.isclose(c[j]/c.sum(),t['c_other'])
    assert np.isclose(r['lost_AP'][i],t['apdrop'])
    assert i!=j
    t['raw_own']=r['target']['mean'][i]/r['target']['ref']
    t['raw_other']=r['target']['mean'][j]/r['target']['ref']
    t['ref_error0']=r['target']['ref']
    t['ref_error1']=r['precursor']['ref']
    t['total_positive']=c.sum()/r['target']['ref']
    t['rest']=1-t['c_own']-t['c_other']
for k in ['raw_own','raw_other','total_positive','rest']:
    o[k]=contrast([ext[r['donor'],r['seed'],r['arm']][k] for r in getblock('hidden',100)])
assert all(t['n_above_half']==24 and min(t['skills'])>.5 and t['margin']>0 for t in control['artificial'] if t['sources']==24)
assert all(t['ndefined']==8 for t in control['artificial'])
assert outs['limit']['above']==0 and all(t['margin']<0 for t in cap)
for key_s,sgn,num in [('rarity',1,2),('weighting',-1,1)]:
    t=outs['hidden100']
    assert sum(np.array(t['mean'][key_s]['fold'])*sgn>0)==num
    assert np.all(np.array(t['zero'][key_s]['fold'])*sgn>0)
    assert np.all(np.array(o['c_own'][key_s]['donor'])*sgn<0)
    assert t['skill0'][key_s]['n_positive_rarity_or_negative_weighting_pairs']==0
assert len({r['sample'] for r in rows.values()})==15
outs['checksums']['receipts.json']=sha('receipts.json')
outs['order']=['1000 cells at 5%','100 cells at 0.5%','100 cells at 5%']
outs['note']='rarity = low minus high, weighting = weighted minus low. Sign counts describe increases with rarity or decreases with weighting for every metric. Only the primary mean replacement score carries directional hypotheses. Toy triples show min, mean, max.'
(root/'summary.json').write_text(json.dumps(outs,indent=2,allow_nan=False)+'\n')
print('Verified 45 fitted models, 45 matched models, 10 toy runs, 8 test donors and 120 main donor-condition-seed records.')
