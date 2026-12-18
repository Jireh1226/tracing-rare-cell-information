"""Independent saved-artifact audit; no producer imports and no fitting."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t
from threadpoolctl import threadpool_limits

ROOT = Path('/work/rare-cell-study')
HERE = ROOT/'interpretation_extension_2026-11-15'
OUT = HERE/'results'
PRIMARY = ROOT/'primary_resolution_2026-11-15'
METRICS = ['mse','bias_squared','centered_error','truth_variance',
           'prediction_variance','covariance','reference_mse',
           'zero_error_contribution','positive_error_contribution','active_fraction']
checks = 0
maximum = 0.

def read(p):
    return json.loads(p.read_text())

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):
            h.update(b)
    return h.hexdigest()

def close(a,b):
    global checks, maximum
    a,b = np.asarray(a,float),np.asarray(b,float)
    assert a.shape == b.shape
    np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-9,equal_nan=True)
    valid=np.isfinite(a)&np.isfinite(b)
    if valid.any(): maximum=max(maximum,float(np.max(np.abs(a[valid]-b[valid]))))
    checks+=1

def compare(frame, expected, keys):
    got=frame.set_index(keys).sort_index()
    exp=pd.DataFrame(expected).set_index(keys).sort_index()
    assert got.index.is_unique and got.index.equals(exp.index)
    close(got[METRICS].to_numpy(),exp[METRICS].to_numpy())

def main():
    assert Path.cwd().resolve()==ROOT
    result=read(OUT/'RESULTS.json'); start=read(OUT/'START.json'); done=read(OUT/'DONE.json')
    assert result['status']==done['status']=='complete'
    assert result['new_fits']==done['new_fits']==start['new_fits']==0
    assert digest(OUT/'RESULTS.json')==done['results_sha256']
    assert digest(HERE/'evaluate_bridge.py')==done['script_sha256']
    assert result['input_hashes']==start['input_hashes']
    for name,h in result['input_hashes'].items(): assert digest(ROOT/name)==h,name
    assert digest(PRIMARY/'analysis/RESULTS.json')=='424035c083b5677681dcaf4e01ae09439b24b4097d9c7b85a1e77d60c9847cd0'
    lock=read(PRIMARY/'LOCK.json')
    for name,h in (lock['hashes']|lock['sample_hashes']).items(): assert digest(ROOT/name)==h,name
    assert read(PRIMARY/'INDEPENDENT_AUDIT.json')['status']=='PASS'
    assert read(PRIMARY/'DONE.json')['status']=='complete'
    fits=read(PRIMARY/'FITS_DONE.json'); assert fits['status']=='complete'
    fits=[r for r in fits['fits'] if r['condition'] in ['low','weighted']]
    assert len(fits)==240
    assert {(r['fold'],r['seed'],r['condition']) for r in fits}=={(f,s,c) for f in range(3) for s in range(10000,10040) for c in ['low','weighted']}
    for r in fits: assert digest(ROOT/r['run']/'selected.npz')==r['selected_sha256']
    gene=pd.read_csv(OUT/'gene_records.csv')
    keys=['fold','seed','condition','donor','group']
    assert len(gene)==38400 and not gene.duplicated(keys+['marker_index']).any()
    assert set(gene.seed)==set(range(10000,10040))
    assert set(gene.condition)=={'low','weighted'} and set(gene.group)=={'cDC2','Pre-cDC','remaining'}
    assert np.isfinite(gene[METRICS]).all().all()
    close(gene.mse.to_numpy(),(gene.bias_squared+gene.centered_error).to_numpy())
    close(gene.centered_error.to_numpy(),(gene.truth_variance+gene.prediction_variance-2*gene.covariance).to_numpy())
    close(gene.mse.to_numpy(),(gene.zero_error_contribution+gene.positive_error_contribution).to_numpy())
    close((gene.zero_count+gene.positive_count).to_numpy(),gene.n.to_numpy())
    for label in ['zero','positive']:
        n=gene[label+'_count']; error=gene[label+'_mse']; active=gene[label+'_active_fraction']
        assert (n>=0).all() and (n==n.astype(int)).all()
        assert error[n==0].isna().all() and active[n==0].isna().all()
        assert error[n>0].notna().all() and active[n>0].between(0,1).all()
        contribution=np.where(n>0,error.fillna(0)*n/gene.n,0)
        close(contribution,gene[label+'_error_contribution'].to_numpy())
    close(gene.active_fraction.to_numpy(),((gene.zero_active_fraction.fillna(0)*gene.zero_count+gene.positive_active_fraction.fillna(0)*gene.positive_count)/gene.n).to_numpy())
    donor=[]
    for key,a in gene.groupby(keys):
        assert sorted(a.marker_index)==list(range(20)) and a.n.nunique()==1 and a.n.iloc[0]>0
        donor.append(dict(zip(keys,key))|{m:float(sum(a[m])/20) for m in METRICS})
    compare(pd.read_csv(OUT/'donor_levels.csv'),donor,keys)
    d=pd.DataFrame(donor); folds=[]; levels=[]
    for key,a in d.groupby(['fold','seed','condition','group']):
        folds.append(dict(zip(['fold','seed','condition','group'],key))|{m:float(sum(a[m])/len(a)) for m in METRICS})
    compare(pd.read_csv(OUT/'fold_levels.csv'),folds,['fold','seed','condition','group'])
    for key,a in d.groupby(['seed','condition','group']):
        assert len(a)==a.donor.nunique()==8 and a.fold.nunique()==3
        base=dict(zip(['seed','condition','group'],key))
        levels.append(base|{'aggregation':'equal_donor'}|{m:float(sum(a[m])/8) for m in METRICS})
        levels.append(base|{'aggregation':'equal_fold'}|{m:float(sum(sum(b[m])/len(b) for _,b in a.groupby('fold'))/3) for m in METRICS})
    compare(pd.read_csv(OUT/'seed_levels.csv'),levels,['aggregation','group','seed','condition'])
    indexed={(r['aggregation'],r['group'],r['seed'],r['condition']):r for r in levels}
    differences=[]
    for agg in ['equal_donor','equal_fold']:
        for group in ['cDC2','Pre-cDC','remaining']:
            for seed in range(10000,10040):
                lo=indexed[agg,group,seed,'low']; hi=indexed[agg,group,seed,'weighted']
                differences.append(dict(aggregation=agg,group=group,seed=seed)|{m:hi[m]-lo[m] for m in METRICS})
    compare(pd.read_csv(OUT/'seed_differences.csv'),differences,['aggregation','group','seed'])
    diff=pd.DataFrame(differences); summaries={(r['aggregation'],r['group'],r['metric']):r for r in result['summary']}
    assert len(summaries)==len(result['summary'])==60
    for (agg,group),a in diff.groupby(['aggregation','group']):
        for m in METRICS:
            x=a[m].to_numpy(); mean=sum(x)/40; sd=np.sqrt(sum((x-mean)**2)/39)
            half=t.isf(.025,39)*sd/np.sqrt(40); s=summaries[agg,group,m]
            assert s['n']==40
            close([s['mean'],s['sd'],s['lower'],s['upper']],[mean,sd,mean-half,mean+half])
    old={(r['fold'],r['seed'],r['condition']):r for r in read(PRIMARY/'analysis/RESULTS.json')['records']}
    low_checks=0
    for key,a in gene[(gene.condition=='low') & gene.group.isin(['cDC2','Pre-cDC'])].groupby(keys):
        f,s,c,donor_name,group=key; a=a.sort_values('marker_index')
        saved=old[f,s,c]['donors'][donor_name]['errors']['target' if group=='cDC2' else 'reference']
        assert (a.n==saved['n']).all()
        close(a.mse.to_numpy(),saved['per_gene_mse'])
        close(a.reference_mse.to_numpy(),saved['per_gene_mean_predictor_mse'])
        close(1-sum(a.mse)/sum(a.reference_mse),saved['retention_score']); low_checks+=1
    assert low_checks==result['low_arm_records_reproduced']==640
    obs=pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    verification=np.load(OUT/'verification_predictions.npz'); expected_keys=set(); manifests=[]; replay=0
    for f in range(3):
        folder=ROOT/f'data/processed/fold_{f}'; meta=read(folder/'manifest.json')
        panel=np.asarray(meta['panel_local']['cDC2']); parts=np.load(folder/'partitions.npz'); rows=parts['test']
        assert len(panel)==len(set(panel))==20
        assert len(rows)==len(set(rows)) and not np.intersect1d(rows,parts['train']).size and not np.intersect1d(rows,parts['validation']).size
        matrix=sparse.load_npz(folder/'expression_log1p.npz'); genes=pd.read_csv(folder/'genes.csv',index_col=0)
        entries=gene[gene.fold==f]
        for j,k in enumerate(panel):
            a=entries[entries.marker_index==j]
            assert set(a.gene_id)=={str(genes.index[k])} and set(a.symbol)=={str(genes.iloc[k].gene_symbols)}
        for donor_name in meta['test_donors']:
            for group in ['cDC2','Pre-cDC','remaining']:
                local=obs.iloc[rows]; mask=local.donor_id.eq(donor_name)
                mask &= ~local.AuthorCellType.isin(['cDC2','Pre-cDC']) if group=='remaining' else local.AuthorCellType.eq(group)
                full_rows=rows[mask.to_numpy()]; assert len(full_rows)>0
                manifests.append(dict(fold=f,donor=donor_name,group=group,n=len(full_rows),rows_sha256=hashlib.sha256(full_rows.tobytes()).hexdigest()))
                a=entries[(entries.donor==donor_name)&(entries.group==group)]
                assert len(a)==40*2*20 and (a.n==len(full_rows)).all()
                selected_rows=full_rows[:64]; x=matrix[selected_rows].toarray().astype(float)
                for fit in fits:
                    if fit['fold']!=f or fit['seed'] not in [10000,10039]: continue
                    weights=np.load(ROOT/fit['run']/'selected.npz'); W=weights['W'].astype(float); b=weights['b'].astype(float)
                    gram=W.T@W
                    p=np.maximum(x@gram[:,panel]+b[panel],0)
                    key=f'f{f}_s{fit["seed"]}_{fit["condition"]}_{donor_name}_{group}'
                    for suffix in ['rows','truth','prediction']: expected_keys.add(key+'_'+suffix)
                    np.testing.assert_array_equal(verification[key+'_rows'],selected_rows)
                    close(verification[key+'_truth'],x[:,panel]); close(verification[key+'_prediction'],p); replay+=1
    assert set(verification.files)==expected_keys and replay==96
    sort=lambda records:sorted(records,key=lambda r:(r['fold'],r['donor'],r['group']))
    assert sort(read(OUT/'evaluation_rows.json'))==sort(manifests)
    assert result['models']==240 and result['seeds']==40 and result['gene_records']==len(gene)
    assert result['undefined_zero_strata']==int(gene.zero_mse.isna().sum())
    assert result['undefined_positive_strata']==int(gene.positive_mse.isna().sum())
    for name,h in result['input_hashes'].items(): assert digest(ROOT/name)==h,name
    outputs={p.name:digest(p) for p in OUT.iterdir() if p.is_file() and p.name!='INDEPENDENT_AUDIT.json'}
    receipt=dict(status='PASS',checks=checks,max_absolute_discrepancy=maximum,raw_replay_groups=replay,
                 low_group_records=low_checks,producer_imported=False,new_fits=0,
                 auditor_sha256=digest(Path(__file__)),output_hashes=outputs)
    with (OUT/'INDEPENDENT_AUDIT.json').open('x') as file: json.dump(receipt,file,indent=2,allow_nan=False)
    print(json.dumps(receipt))

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
