"""Aggregate the saved program and cell-type readouts for the five-page report.
This script reads per-fit results, not gene matrices. No model is refit here.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

BASE = Path(__file__).resolve().parent
REVIEW = BASE.parent / 'neuron_sharing_review_2026-12-15'
ARMS = ('high', 'low', 'weighted')
HASHES = {
    'jarvis_eval8.json': '00895faccbb314bda881a274efac5e46ae554006f4839fa5b73caff1ec078838',
    'jarvis_eval9.json': 'ed65d09117fcfc07d0a5e8720c8f343b771682a054fb51668a62abb736188db5',
}

def read_verified(name):
    content = (REVIEW / 'results' / name).read_bytes()
    assert hashlib.sha256(content).hexdigest() == HASHES[name], name
    return json.loads(content)

def index(rows, model, seeds):
    subset = [r for r in rows if r['model'] == model]
    indexed = {(r['fold'], r['seed'], r['arm']): r for r in subset}
    assert len(indexed) == len(subset)
    assert set(indexed) == {(f, s, a) for f in range(3) for s in seeds for a in ARMS}
    return indexed

def average_precision(records, seeds, field):
    # Folds contain three, two and three held-out donors respectively.
    def donor_mean(s, a):
        parts = [records[f,s,a][field]['all'] for f in range(3)]
        assert list(map(len, parts)) == [3,2,3]
        return np.mean(np.concatenate(parts))
    return np.array([[donor_mean(s,a) for a in ARMS] for s in seeds])

def analyze_programs():
    all_seeds = range(10000,10040)
    first = range(10000,10005)
    followup = range(10005,10040)
    a = read_verified('jarvis_eval8.json')
    b = read_verified('jarvis_eval9.json')
    auto = index(a, 'original', all_seeds)
    scores = index(b, 'original', all_seeds)
    pca = index(a, 'pca', first)
    info = {r['fold']:r for r in b if r['model']=='programs'}
    assert {r['fold']:r['top'] for r in a if r['model']=='programs'} == {
        f:info[f]['top'] for f in range(3)}
    fields = {}
    for f,prog in info.items():
        types = prog['top']
        j = prog['dendritic']
        assert len(types)==20 and types.count('cDC2')==1 and types[j]=='cDC2'
        scale = prog['truth']['cDC2']
        assert scale>0 and prog['size']['cDC2']>=20
        for s in followup:
            for arm in ARMS:
                key = (f,s,arm)
                r, row = auto[key], scores[key]
                lin, dec = np.array(r['linear']), np.array(r['own'])
                assert lin.shape==dec.shape==(20,) and lin.sum()<=8.000001
                np.testing.assert_allclose([lin[j],dec[j]],[row['linear_r2'],row['own_r2']],atol=1e-8)
                cos = np.zeros((20,20))
                cos[np.triu_indices(20,1)] = r['cos']
                cos = cos + cos.T
                np.testing.assert_allclose(cos[j]+np.eye(20)[j],row['cos'],atol=1e-8)
                # Overlap with a second recovered program is checked separately
                # from the two recovery scores. The original directions use W A.
                ok = dec >= .5
                partners = np.abs(cos[np.ix_(ok,ok)]) > 1e-8
                assert partners.any(axis=1).all()
                values = dict(overlap=np.sqrt((cos[j]**2).sum()/19),
                              linear=lin[j], decoder=dec[j], advantage=dec[j]-lin[j],
                              others=np.delete(dec,j).mean(), linear_count=(lin>=.5).sum(),
                              decoded_count=ok.sum(), only=(ok & (lin<.5)).sum(),
                              cdc2=row['linear']['cDC2']/scale,
                              cd14=row['linear']['CD14 Mono']/scale,
                              adjusted_overlap=np.sqrt(np.mean(np.delete(row['cos_adjusted'],j)**2)))
                for name,v in values.items():
                    fields.setdefault(name, np.zeros((35,3,3)))[s-10005,ARMS.index(arm),f]=v
    observed_monocyte = [p['truth']['CD14 Mono']/p['truth']['cDC2'] for p in info.values()]
    nearest = {}
    for f,prog in info.items():
        nearest[f] = []
        for arm in ARMS:
            c = np.mean([scores[f,s,arm]['cos'] for s in followup],axis=0)
            c[prog['dendritic']] = -np.inf
            label = prog['top'][c.argmax()]
            assert label in ('CD14 Mono','CD16 Mono')
            nearest[f].append(label)
    seed_means={k:v.mean(axis=2) for k,v in fields.items()}
    assert (np.diff(seed_means['linear'],axis=1)[:,0]<0).all()
    assert (np.diff(seed_means['linear'],axis=1)[:,1]>0).all()
    delta = np.diff(seed_means['advantage'],axis=1)
    # 0.975 quantile for the paired t interval with 34 degrees of freedom.
    radius = 2.032244509317718 * delta.std(axis=0,ddof=1) / np.sqrt(len(followup))
    changes = np.stack([delta.mean(0),delta.mean(0)-radius,delta.mean(0)+radius],axis=1)
    base = average_precision(auto, all_seeds, 'ap_activations')
    output = average_precision(auto, all_seeds, 'ap_output')
    pca_ap = average_precision(pca, first, 'ap_activations')
    return dict(source_sha256=HASHES,conditions=list(ARMS),program_fits=315,
                observed_cd14_per_fold=observed_monocyte,
                observed_cd14=float(np.mean(observed_monocyte)),
                seed_counts=dict(programs=len(followup),activations=len(base),
                                 decoded=len(output),pca=len(pca_ap)),
                split='3 folds averaged within each of seeds 10005–10039, same eight donors',
                statistic='squared correlation on the cells used for program score calibration',
                means={k:v.mean(0).tolist() for k,v in seed_means.items()},
                closest_monocyte_by_fold=nearest,
                advantage_change_mean_and_95ci=changes.tolist(),
                ap_activations_40=base.mean(0).tolist(),ap_output_40=output.mean(0).tolist(),
                ap_pca_5=pca_ap.mean(0).tolist(),
                ap_activations_35=base[5:].mean(0).tolist(),ap_output_35=output[5:].mean(0).tolist())

if __name__=='__main__':
    print(json.dumps(analyze_programs(),indent=2))
