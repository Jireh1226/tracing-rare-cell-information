"""Separate arithmetic and aggregation checks for the amended artifact analysis."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import digest, guard, now, save


def run(root):
    out=root/'amendment_v2/analysis_original'
    geo=pd.read_csv(out/'geometry.csv');err=pd.read_csv(out/'retention.csv')
    old=json.loads((root/'results/analysis_v1/RESULTS.json').read_text())['records']
    checks=0
    for rec in old:
        g=geo[(geo.fold==rec['fold'])&(geo.seed==rec['seed'])&(geo.width==rec['width'])&
              (geo.model==rec['model'])&(geo.condition==rec['condition'])&(geo.checkpoint=='selected')]
        np.testing.assert_allclose(g.D.mean(),rec['geometry']['A'],rtol=1e-10,atol=1e-13)
        meta=json.loads((root/f"data/processed/fold_{rec['fold']}/manifest.json").read_text())
        indices=np.array(meta['panel_local']['cDC2'])
        a=np.load(root/rec['run']/'selected.npz');W=a['W'].astype(float)
        gram=W[:,indices].T@W
        D=np.square(np.square(W[:,indices]).sum(0))/np.square(gram).sum(1)
        genes=pd.read_csv(root/f"data/processed/fold_{rec['fold']}/genes.csv",index_col=0)
        saved=g.set_index('gene_id').loc[genes.index[indices]]
        np.testing.assert_allclose(saved.D,D,rtol=1e-10,atol=1e-13)
        assert np.all(saved.restricted_D>=saved.D-1e-12)
        assert np.all(saved.leverage>=saved.D-1e-10)
        checks+=1
    assert checks==135
    # Every condition/seed has 8 test donors; folds of unequal sizes must not
    # be averaged equally in reconstruction summaries.
    for key,g in err.groupby(['model','width','checkpoint','seed','condition','gene']):
        if g.fold.nunique()==3:
            assert g.donor.nunique()==8 and len(g)==8
    original_genes=set(geo.gene)
    assert {'CD1C','CLEC10A'}<=original_genes and len(original_genes)>=20
    save(root/'amendment_v2/existing_analysis_audit.json',{'status':'passed','utc':now(),
        'original_selected_A_reproduced':checks,'independent_direct_Gram_checks':checks,
        'all_marker_reporting':True,'donor_macro_checks':True,
        'input_hashes':{n:digest(out/n) for n in ['geometry.csv','retention.csv','contrasts.json','exposure.csv']},
        'scope':'Independent numerical formula and grouping checks on shared prepared inputs; not biological validation'})
    print('Amended geometry and grouping checks passed for all 135 original fits')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();run(guard(a.root))
