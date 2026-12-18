"""Independent completion-gated moment/paired accounting audit; no fitting."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t
from threadpoolctl import threadpool_limits

ROOT=Path('/work/rare-cell-study')

def run():
    base=ROOT/'mechanism_v5';out=base/'capacity_accounting'
    receipt=json.loads((out/'SUMMARY.json').read_text());assert receipt['status']=='complete'
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1048576),b''):h.update(block)
        return h.hexdigest()
    for name,h in receipt['input_hashes'].items():assert digest(ROOT/name)==h,name
    for name,h in receipt['output_hashes'].items():assert digest(out/name)==h,name
    raw=pd.read_csv(out/'scores.csv',keep_default_na=False)
    assert len(raw)==320 and not raw.duplicated(['fold','seed','training','priority','donor','gene']).any()
    max_error=0.;matrices=0;accounts={};ranks={}
    def check(a,b):
        nonlocal max_error
        a=np.asarray(a,float);b=np.asarray(b,float)
        np.testing.assert_allclose(a,b,atol=2e-10,rtol=2e-9,equal_nan=True)
        finite=np.isfinite(a)&np.isfinite(b)
        if finite.any():max_error=max(max_error,float(np.max(np.abs(a-b)[finite])))
    def num(v):return float(v) if v!='' else np.nan
    def inverse_action(A,b):
        vals,vec=np.linalg.eigh(A)
        if not len(vals):return np.zeros_like(b)
        keep=vals>1e-15*np.max(np.abs(vals))
        return vec[:,keep]@((vec[:,keep].T@b)/vals[keep])
    for row in raw.to_dict('records'):
        f,s,p=row['fold'],row['seed'],row['priority'];training,donor,gene=row['training'],row['donor'],row['gene']
        name=f'f{f}_s{s}_{training}_p{p}_{donor}.npz';a=np.load(out/'moments'/name)
        j=['CLEC10A','CD1C'].index(gene);q=a['q'][:,j];other=a['q'][:,1-j];var=float(a['variances'][j])
        C=a['Crest']+a['variances'][1-j]*np.outer(other,other);eigen=np.linalg.eigvalsh(C)
        check(ast.literal_eval(row['covariance_eigenvalues']),eigen)
        leverage=float(q@q);check(row['p'],leverage);check(row['variance'],var)
        if var==0 or leverage==0:
            capacity=np.nan if var==0 else 0.;tau=eta=logit=logeta=logodds=np.nan
            boundary='zero_variance' if var==0 else 'zero_column'
        else:
            # Householder basis, independently of the producer's SVD basis.
            v=q/np.sqrt(leverage);a0=v.copy();a0[0]-=1
            H=np.eye(len(q)) if np.linalg.norm(a0)<1e-14 else np.eye(len(q))-2*np.outer(a0,a0)/(a0@a0)
            U=H[:,1:];A=U.T@C@U;b=U.T@C@v
            tau0=float(v@C@v-b@inverse_action(A,b));assert tau0>=-1e-12;tau=max(0.,tau0)
            check(row['tau_raw'],tau0)
            capacity=float(var*q@inverse_action(C+var*np.outer(q,q),q))
            check(capacity,leverage*var/(leverage*var+tau))
            boundary='unit_leverage' if leverage>=1 else 'zero_context_residual' if tau==0 else ''
            eta=tau/(1-leverage) if leverage<1 else np.nan
            logit=float(np.log(leverage/(1-leverage))) if leverage<1 else np.nan
            logeta=float(np.log(eta)) if eta>0 and np.isfinite(eta) else np.nan
            logodds=float(np.log(leverage*var/tau)) if tau>0 else np.nan
            if not boundary:check(logodds,logit+np.log(var)-logeta)
            check(num(row['direct_capacity']),capacity)
        for k,value in [('capacity',capacity),('tau2',tau),('eta',eta),('logit_p',logit),('log_eta',logeta),('log_odds',logodds)]:check(num(row[k]),value)
        assert row['boundary']==boundary
        ranks[int(row['orthogonal_rank'])]=ranks.get(int(row['orthogonal_rank']),0)+1
        accounts[(f,s,p,donor,gene,training)]=dict(capacity=capacity,logit=logit,logeta=logeta,logodds=logodds,boundary=boundary)
    paired=pd.read_csv(out/'paired_components.csv');assert len(paired)==160
    metrics=['capacity_change','allocation_log_change','context_log_change','log_odds_change']
    expected=[]
    for row in paired.to_dict('records'):
        key=tuple(row[k] for k in ['fold','seed','priority','donor','gene']);a=accounts[key+('factual',)];b=accounts[key+('shuffled',)]
        values=[b['capacity']-a['capacity'],b['logit']-a['logit'],a['logeta']-b['logeta'],b['logodds']-a['logodds']]
        check([row[m] for m in metrics],values);defined=a['boundary']==b['boundary']==''
        assert bool(row['defined'])==defined
        if defined:check(values[1]+values[2],values[3])
        expected.append({k:row[k] for k in ['fold','seed','priority','donor','gene']}|dict(zip(metrics,values))|dict(defined=defined))
    frame=pd.DataFrame(expected);savedseed=pd.read_csv(out/'seed_components.csv');assert len(savedseed)==20
    seedvalues={}
    for key,g in frame.groupby(['priority','gene','seed']):
        assert len(g)==g.donor.nunique()==8
        values=[float(g[m].mean()) if np.isfinite(g[m]).all() and (m=='capacity_change' or g.defined.all()) else np.nan for m in metrics]
        seedvalues[key]=values
        row=savedseed[(savedseed.priority==key[0])&(savedseed.gene==key[1])&(savedseed.seed==key[2])];assert len(row)==1
        check(row[metrics].to_numpy().ravel(),values)
    contrasts=pd.read_csv(out/'contrasts.csv');assert len(contrasts)==16
    for row in contrasts.to_dict('records'):
        j=metrics.index(row['metric']);values=np.array([seedvalues[row['priority'],row['gene'],s][j] for s in range(5)])
        if np.isfinite(values).all():
            mean=values.mean();margin=t.ppf(.975,4)*values.std(ddof=1)/np.sqrt(5);wanted=[mean,mean-margin,mean+margin]
        else:wanted=[np.nan]*3
        check([row[k] for k in ['mean','low','high']],wanted);assert row['n']==5
    # Bounded independent raw covariance replay, all four f0s0 codes and three donors.
    obs=pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    data=ROOT/'data/processed/fold_0';x=sparse.load_npz(data/'expression_log1p.npz').astype(float)
    genes=pd.read_csv(data/'genes.csv',index_col=0).gene_symbols.to_numpy();ix=np.array([np.flatnonzero(genes==n).item() for n in ['CLEC10A','CD1C']])
    part=np.load(data/'partitions.npz');tt=part['test'][obs.AuthorCellType.to_numpy()[part['test']]=='cDC2']
    for training in ['factual','shuffled']:
        for priority in [0,1]:
            name=f'f0_s0_{training}_p{priority}';Q=np.load(base/'named_scores/parts'/f'{name}.npz')['Q']
            keep=np.ones(x.shape[1],bool);keep[ix]=False
            for donor in np.unique(obs.donor_id.to_numpy()[tt]):
                a=np.load(out/'moments'/f'{name}_{donor}.npz');rows=tt[obs.donor_id.to_numpy()[tt]==donor]
                np.testing.assert_array_equal(rows,a['rows']);check(a['q'],Q[:,ix])
                z=np.asarray(x[rows][:,keep]@Q[:,keep].T);z-=z.mean(0)
                check(a['Crest'],z.T@z/len(z));check(a['variances'],x[rows][:,ix].toarray().var(0));matrices+=1
    return dict(status='PASS',moment_capacity_rows=320,paired_rows=160,seed_rows=20,intervals=16,
        raw_covariance_replays=matrices,orthogonal_rank_counts=ranks,boundaries=int((raw.boundary!='').sum()),
        verified_input_hashes=len(receipt['input_hashes']),verified_output_hashes=len(receipt['output_hashes']),
        max_absolute_discrepancy=max_error,no_predictive_fits_or_training=True,
        contrasts=contrasts.to_dict('records'))

if __name__=='__main__':
    with threadpool_limits(limits=2):print(json.dumps(run(),indent=2))
