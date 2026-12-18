"""Observed RNA support for fixed markers in the actual paired training samples."""
from pathlib import Path
import json
import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'output/hao';OUT=DATA/'rarity_mechanism'
def main():
    with np.load(DATA/'metadata.npz') as f:m={k:f[k] for k in f.files}
    ci={c:i for i,c in enumerate(m['cell_id'])};x=sparse.load_npz(DATA/'log_tcells.npz')
    panels={'gdT':['TRGV9','TRDV2','TRDC'],'MAIT':['SLC4A10','TRAV1-2','LTK']};rows=[]
    for fold in range(4):
        for seed in range(3):
            for cond in ['high','low','weighted']:
                s=np.load(OUT/f'fold{fold}/sample_{seed}_{cond}.npz');idx=np.array([ci[c] for c in s['cell_id']])
                for target,syms in panels.items():
                    for sym in syms:
                        j=np.flatnonzero(m['gene_symbol']==sym);assert len(j)==1
                        values=x[idx,j[0]].toarray().ravel();mask=m['celltype.l2'][idx]==target
                        rows.append({'fold':fold,'seed':seed,'condition':cond,'target':target,'symbol':sym,
                            'target_cells':int(mask.sum()),'target_detected':int(np.sum(values[mask]>0)),
                            'other_detected':int(np.sum(values[~mask]>0)),
                            'target_mean_expression':float(values[mask].mean()),
                            'target_weighted_detected_mass':float(s['weights'][mask&(values>0)].sum())})
    result={'status':'complete','rows':rows,'meaning':'Observed marker support in the actual RNA samples. Zero measurements may reflect assay sampling or biological variation; they do not invalidate the multimodal labels.'}
    (OUT/'MARKER_SUPPORT.json').write_text(json.dumps(result,indent=2)+'\n')
    print('MARKER_SUPPORT_COMPLETE',len(rows),flush=True)

if __name__=='__main__':main()
