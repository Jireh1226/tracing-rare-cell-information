"""Independent integrity/split audit of saved preparation artifacts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from build_raw_cache import ROOT, save_json, sha256


def main():
    assert Path.cwd().resolve()==ROOT
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    donors,labels = obs.donor_id.to_numpy(),obs.AuthorCellType.to_numpy()
    all_tests = []
    reports = []
    for fold in range(3):
        folder = ROOT/f'data/processed/fold_{fold}'
        m = json.loads((folder/'manifest.json').read_text())
        p = np.load(folder/'partitions.npz')
        parts = {key:set(p[key].tolist()) for key in p.files}
        assert set(parts)=={'train','probe','validation','test'}
        for key in parts:
            assert len(parts[key])==len(p[key])
            for other in parts:
                if key!=other:
                    assert not parts[key]&parts[other]
        assert set.union(*parts.values())==set(range(len(obs)))
        for key,listed in [('train','train_donors'),('probe','train_donors'),('validation','validation_donors'),('test','test_donors')]:
            assert set(donors[p[key]])==set(m[listed])
        all_tests.extend(p['test'].tolist())
        probe_labels = labels[p['probe']]
        assert len(probe_labels)==500 and sum(probe_labels=='cDC2')==100 and sum(probe_labels=='Pre-cDC')==100
        assert parts['train']==set(m['preprocessing_rows'])
        assert sha256(folder/'expression_log1p.npz')==m['expression_sha256']
        matrix = sparse.load_npz(folder/'expression_log1p.npz')
        assert matrix.shape==(96791,2000) and np.isfinite(matrix.data).all() and (matrix.data>=0).all()
        saved_mean = np.load(folder/'training_reference_mean.npy')
        np.testing.assert_allclose(np.asarray(matrix[p['train']].mean(axis=0)).ravel(),saved_mean,atol=2e-5,rtol=2e-4)
        for label in ['cDC2','Pre-cDC']:
            panel = m['panel_local'][label]
            other = 'Pre-cDC' if label=='cDC2' else 'cDC2'
            assert len(panel)==20 and len(set(panel))==20
            for donor in m['train_donors']:
                rows = p['train'][donors[p['train']]==donor]
                pos = rows[labels[rows]==label]
                neg = rows[labels[rows]==other]
                assert len(pos)>=20 and len(neg)>=20
                xp,xn = matrix[pos][:,panel],matrix[neg][:,panel]
                assert (np.asarray(xp.mean(0)-xn.mean(0)).ravel()>0).all()
                assert (np.asarray((xp>0).mean(0)).ravel()>=.1).all()
        for sample in m['sampling']:
            path = folder/f"samples_seed_{sample['seed']}.npz"
            assert sha256(path)==sample['sha256']
            s = np.load(path)
            for key in ['low','high','weighted']:
                assert len(s[key])==20000 and len(np.unique(s[key]))==20000
                assert set(s[key])<=parts['train']
            assert sum(labels[s['low']]=='cDC2')==100
            assert sum(labels[s['high']]=='cDC2')==1000
            np.testing.assert_array_equal(s['low'],s['weighted'])
            w = s['weights']
            np.testing.assert_allclose(w.mean(),1)
            np.testing.assert_allclose(w[labels[s['weighted']]=='cDC2'].sum()/w.sum(),.05)
        reports.append({'fold':fold,'probe_disjoint':True,'training_only_panels':True,
                        'paired_draw_checks':5,'sha256_checks':True})
    assert len(all_tests)==96791 and len(set(all_tests))==96791
    result = {'status':'passed','each_cell_tested_once':True,'folds':reports,
              'scope':'integrity only; no predictions or test performance calculated',
              'script_sha256':sha256(Path(__file__))}
    save_json(ROOT/'manifests/preparation_audit.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
