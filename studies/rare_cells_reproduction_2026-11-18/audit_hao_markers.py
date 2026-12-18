"""Coverage of the SCA paper's fixed markers; descriptive, not a label definition."""
from pathlib import Path
import json
import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'output/hao'
PANELS={'MAIT':['SLC4A10','TRAV1-2','LTK'],'gdT':['TRGV9','TRDV2','TRDC']}

def main():
    meta=np.load(DATA/'metadata.npz')
    raw=sparse.load_npz(DATA/'raw_tcells.npz')
    results=[]
    for target,symbols in PANELS.items():
        for symbol in symbols:
            ix=np.flatnonzero(meta['gene_symbol']==symbol)
            assert len(ix)==1,(symbol,ix)
            gene=str(meta['gene_id'][ix[0]])
            counts=raw[:,ix[0]].toarray().ravel()
            for donor in np.unique(meta['donor']):
                for group in ['target','other_T']:
                    mask=(meta['donor']==donor)&((meta['celltype.l2']==target) if group=='target' else (meta['celltype.l2']!=target))
                    results.append({'target':target,'symbol':symbol,'gene_id':gene,'donor':donor,
                        'group':group,'cells':int(mask.sum()),'detected_cells':int((counts[mask]>0).sum()),
                        'detection_fraction':float(np.mean(counts[mask]>0))})
    filters=[]
    for fold in range(4):
        for seed in range(3):
            split=np.load(DATA/f'readouts_fold{fold}/split_seed{seed}.npz')
            for r in results:
                if r['donor']!='P1' or r['group']!='target':continue
                filters.append({'fold':fold,'seed':seed,'symbol':r['symbol'],
                                'retained_by_training_filter':bool(r['gene_id'] in split['genes'])})
    result={'scope':'Descriptive assay and feature-filter coverage. These markers were used by SCA for Smart-seq3 groups; they do not define the Hao labels, and absence of one variable TCR segment does not disprove a gamma-delta identity.',
            'source':'https://pmc.ncbi.nlm.nih.gov/articles/PMC10464206/',
            'rows':results,'training_filter':filters}
    (DATA/'MARKER_COVERAGE.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Marker coverage complete:',len(results),'donor/group rows,',len(filters),'filter checks',flush=True)

if __name__=='__main__':main()
