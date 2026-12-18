"""Pair the original review's post-activation ablations and independently replayed marker scores.
Reads the neighboring review folder. No classifier or autoencoder is trained here.
"""
from pathlib import Path
import numpy as np, json
here=Path(__file__).resolve().parent
root=here.parents[1]/'neuron_sharing_review_2026-12-15'/'results'
arms=('high','low','weighted')
def index(rows):
    rows=list(rows)
    z={(r['model'],r['fold'],r['seed'],r['arm']):r for r in rows}
    assert len(z)==len(rows)==90
    return z
fits=index(json.loads((here/'feature_geometry.json').read_text()))
match={(r['model'],r['fold'],r['seed'],r['arm']):r['fit'] for r in json.loads((here/'observed.json').read_text())['rows'] if r['epoch']==100}
assert {k:r['fit'] for k,r in fits.items()}==match
effects=index(x for x in json.loads((root/'jarvis_eval2.json').read_text())['main'] if x['model'] in ('original','hidden'))
skills=index(json.loads((root/'jarvis_eval4.json').read_text()))
def share(r):
    e=np.maximum(0,r['single'])
    assert e.shape==(8,) and e.sum()>0 and np.isclose(np.linalg.norm(r['u']),1)
    return e/e.sum()
def pair(a,b):
    return (np.minimum(share(a),share(b)).sum(),np.dot(a['u'],b['u'])**2)
def summary(y):
    arr=np.array(y).reshape(15,3)
    return dict(mean=arr.mean(0).tolist(),increases_with_rarity=int(sum(arr[:,1]>arr[:,0])),decreases_with_weight=int(sum(arr[:,2]<arr[:,1])),minimum=float(arr.min()),maximum=float(arr.max()))
res={}
for m in ('original','hidden'):
    vals={}
    for f in range(3):
        for s in range(10000,10005):
            for a in arms:
                k=(m,f,s,a)
                fit=fits[k]
                e=effects[k]['dirs']
                for p in ['pre','mono']:
                    for q,v in zip(['reliance','squared_cosine'],pair(e['cDC2'],e[p])):
                        vals.setdefault(p+'_'+q,[]).append(v)
                y=np.array(fit['r2'])
                np.testing.assert_allclose(y,skills[k]['all']['net'],atol=1e-8)
                target=y[:20]>=.5
                masked=np.asarray(skills[k]['all']['loo'][:20],dtype=float)
                assert np.isfinite(masked).all()
                vals.setdefault('target_still_recovered_after_mask',[]).append(int((target&(masked>=.5)).sum()))
                for t in (.5,.7,.8):
                    passed=y>=t
                    for what,z in [('all',passed),('target',passed&(np.arange(40)<20))]:
                        mask=z.copy()
                        if m=='original' and mask.any():
                            # Each retained gene must have a nonorthogonal partner
                            # among the other genes retained at the same threshold.
                            mat=np.array(fit['abs_cos'])[mask][:,mask]
                            x=mat.max(axis=1)
                            if t==.5:vals.setdefault(what+'_weakest_max_cosine',[]).append(float(x.min()))
                            mask[z]=x>1e-8
                        vals.setdefault(what+str(t),[]).append(int(mask.sum()))
                vals.setdefault('relu_only_at_0.5',[]).append(int(((y>=.5)&(np.array(skills[k]['all']['lin'])<.5)).sum()))
    res[m]={k:summary(v) for k,v in vals.items()}
    res[m]['mask_audit']=dict(original_count=sum(vals['target0.5']),after_mask_count=sum(vals['target_still_recovered_after_mask']))
    print(m)
    for k,g in res[m].items():
        if k=='mask_audit':print(k,g);continue
        print(k,np.round(g['mean'],4),g['increases_with_rarity'],g['decreases_with_weight'],[round(g[q],4) for q in ['minimum','maximum']])
(here/'paired_geometry.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
