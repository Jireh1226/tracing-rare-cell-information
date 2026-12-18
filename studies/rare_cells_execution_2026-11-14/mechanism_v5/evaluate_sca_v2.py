"""Original secondary held-out SCA comparison, after all60 selections finish."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),str(ROOT/'amendment_v2')]
from common import guard,digest,save,now
from readouts import ap_with_null
from summarize_results import interval


def run(root):
    source=HERE/'sca_v2_readouts/SUMMARY.json';selection=json.loads(source.read_text())
    assert selection['status']=='complete' and len(selection['records'])==60
    assert all(digest(root/p)==h for p,h in selection['input_hashes'].items())
    original=root/'results/analysis_v1/RESULTS.json';old=json.loads(original.read_text())
    mainpath=root/'results/main_fits_v1/SUMMARY.json';main=json.loads(mainpath.read_text())
    assert old['status']==main['status']=='complete' and old['main_fits_sha256']==digest(mainpath)
    fits={(r['fold'],r['seed'],r['condition'],r['width_role']):r for r in main['fits'] if r['model']=='relu' and r['condition'] in ['high','low']}
    assert len(fits)==60 and {(r['fold'],r['seed'],r['condition'],r['role']) for r in selection['records']}==set(fits)
    lookup={r['run']:r for r in old['records']}
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    target=(obs.AuthorCellType=='cDC2').to_numpy();related=obs.AuthorCellType.isin(['cDC2','Pre-cDC']).to_numpy();donors=obs.donor_id.to_numpy()
    out=HERE/'sca_v2_analysis';out.mkdir(exist_ok=False);rows=[]
    for r in selection['records']:
        folder=root/r['folder'];assert digest(folder/'scores.npz')==r['scores_sha256'];assert digest(folder/'selection.json')==r['selection_sha256']
        assert all(digest(folder/n)==h for n,h in r['artifact_hashes'].items())
        configs=json.loads((folder/'selection.json').read_text())['configurations']
        assert len(configs)==18 and not any(c.get('warnings') for c in configs)
        scores=np.load(folder/'scores.npz');parts=np.load(root/f"data/processed/fold_{r['fold']}/partitions.npz")
        originalfit=fits[(r['fold'],r['seed'],r['condition'],r['role'])];assert originalfit['width']==r['width']
        previous=lookup[originalfit['run']]
        assert set(previous['donors'])==set(donors[parts['test']])
        for donor,detail in previous['donors'].items():
            rr=parts['test'][(donors[parts['test']]==donor)&related[parts['test']]]
            ident={k:r[k] for k in ['fold','seed','condition','role','width']};ident['donor']=donor
            for family,key in [('SCA_MLP','mlp'),('SCA_linear','linear')]:
                measured=ap_with_null(target[rr],scores[key][rr],100000+int(donor.split('BM')[-1]))
                rows.append(ident|dict(arm=family)|measured)
            for family,key in [('original_MLP','mlp'),('original_linear','linear')]:
                oldscore=detail['identification'][key]
                assert oldscore['n']==len(rr) and oldscore['positives']==int(target[rr].sum())
                np.testing.assert_allclose(oldscore['prevalence'],target[rr].mean(),atol=1e-12)
                rows.append(ident|dict(arm=family)|detail['identification'][key])
    frame=pd.DataFrame(rows);assert len(frame)==640
    assert not frame.duplicated(['fold','seed','condition','role','donor','arm']).any()
    frame.to_csv(out/'donor_scores.csv',index=False)
    keys=['role','condition','seed','arm'];assert (frame.groupby(keys).donor.nunique()==8).all()
    seed=frame.groupby(keys,as_index=False)[['AP','AP_minus_shuffle']].mean();seed.to_csv(out/'seed_metrics.csv',index=False)
    result={}
    for role in ['primary','sensitivity']:
        for c in ['low','high']:
            g=seed[(seed.role==role)&(seed.condition==c)];p=g.pivot(index='seed',columns='arm',values='AP').reindex(range(5))
            assert np.isfinite(p.to_numpy()).all()
            result[role+'_'+c]=dict(levels={a:interval(p[a]) for a in p.columns},
                SCA_MLP_minus_original_MLP=interval(p.SCA_MLP-p.original_MLP),
                descriptive_SCA_linear_minus_original_linear=interval(p.SCA_linear-p.original_linear))
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),results=result,
        selection_sha256=digest(source),original_analysis_sha256=digest(original),main_fits_sha256=digest(mainpath),
        scope='Secondaryfullprocedurecomparison; paired5seedintervalsconditionaloneightdonors; noH1/H2rescue'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);run(guard(p.parse_args().root))
