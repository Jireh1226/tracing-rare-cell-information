"""Independent barcode, neighbour, perturbation and coordinate-profile audit."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'4')
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import json
import hashlib
import argparse
import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'output/hao';OUT=DATA/'cell_tracking'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(folds):
    with np.load(DATA/'metadata.npz') as loaded:meta={k:loaded[k] for k in loaded.files}
    ci={c:i for i,c in enumerate(meta['cell_id'])};gi={g:i for i,g in enumerate(meta['gene_id'])}
    x=sparse.load_npz(DATA/'log_tcells.npz');units=0;variants=0;sampled=0
    for fold in folds:
        folder=OUT/f'fold{fold}'
        with np.load(folder/'identities.npz') as loaded:ids={k:loaded[k] for k in loaded.files}
        ref=np.array([ci[c] for c in ids['reference_id']]);query=np.array([ci[c] for c in ids['query_id']]);genes=np.array([gi[g] for g in ids['gene_id']])
        split=np.load(DATA/f'readouts_fold{fold}/split_seed0.npz')
        assert set(ids['reference_id'])<=set(np.r_[split['representation_cells'],split['classifier_cells']])
        assert set(ids['query_id'])==set(c for c in split['test_cells'] if meta['celltype.l2'][ci[c]] in ['gdT','MAIT'])
        assert not set(meta['donor'][ref])&set(meta['donor'][query])
        np.testing.assert_array_equal(ids['query_label'],meta['celltype.l2'][query]);np.testing.assert_array_equal(ids['reference_label'],meta['celltype.l2'][ref])
        assert max(np.unique(ids['reference_label'],return_counts=True)[1])<=200
        allrows=[]
        for stage in ['natural','controlled']:allrows+=load(folder/f'RESULTS_{stage}.json')
        models=sorted(set(r['model'] for r in allrows));assert len(models)==20
        for name in models:
            unit=folder/name;lock=load(unit/'LOCK.json');assert load(unit/'DONE.json')['status']=='complete'
            assert sha(ROOT/'track_hao_cells.py')==lock['script_hash']
            assert sha(ROOT/'CELL_TRACKING_PROTOCOL.md')==lock['protocol_hash']
            if lock['source'] is not None:assert sha(ROOT/lock['source'])==lock['source_hash']
            sample=np.unique(np.linspace(0,len(query)-1,4,dtype=int))
            if name=='expression':
                ref_values=x[ref][:,genes].toarray().astype(float)
                q=x[query[sample]][:,genes].toarray().astype(float);w=None
            else:
                saved=np.load(unit/'coordinates.npz');ref_values=saved['reference'];q=saved['query'][sample].copy()
                source=ROOT/lock['source']
                if source.suffix=='.pt':w=torch.load(source,map_location='cpu',weights_only=True)['W'].numpy()
                else:w=np.load(source)['components'][:int(name[11:]) if name.startswith('natural_PCA') else 50]
                expected=x[query[sample]][:,genes].astype(float)@w.T
                np.testing.assert_allclose(q,expected,rtol=1e-8,atol=1e-8)
                expected_ref=x[ref][:,genes].astype(float)@w.T
                np.testing.assert_allclose(ref_values,expected_ref,rtol=1e-8,atol=1e-8)
                profiles=saved['centroid_profiles'];rot=saved['rotation']
                np.testing.assert_allclose(rot.T@rot,np.eye(len(rot)),atol=1e-12)
                np.testing.assert_allclose(profiles@rot,saved['rotated_profiles'],atol=1e-10)
                np.testing.assert_allclose(profiles@profiles.T,(profiles@rot)@(profiles@rot).T,atol=1e-8)
            for variant in ['original','markers_removed','matched_removed']:
                nn=np.load(unit/f'neighbors_{variant}.npz');m=np.load(unit/f'cell_metrics_{variant}.npz')
                assert nn['indices'].shape==(len(query),50)
                assert np.all(nn['indices']>=0) and np.all(nn['indices']<len(ref))
                for k in [15,50]:
                    expected=np.mean(ids['reference_label'][nn['indices'][:,:k]]==ids['query_label'][:,None],axis=1)
                    np.testing.assert_allclose(expected,m[f'purity{k}'],atol=1e-12)
                for j,qi in enumerate(sample):
                    qq=q[j].copy()
                    if variant!='original':
                        target=ids['query_label'][qi];cols=ids[f'{target}_'+('markers' if variant=='markers_removed' else 'matched')]
                        if w is None:qq[cols]=0
                        else:qq-=np.asarray(x[query[qi],genes[cols]].toarray()).ravel()@w[:,cols].T
                    # Direct vector differences, independent of the producer's Gram-distance formula.
                    dist=np.sum((ref_values-qq)**2,axis=1)
                    order=np.argsort(dist,kind='stable')[:50]
                    np.testing.assert_array_equal(order,nn['indices'][qi])
                    np.testing.assert_allclose(np.sqrt(dist[order]),nn['distances'][qi],rtol=1e-8,atol=1e-7)
                    sampled+=1
                for row in [r for r in allrows if r['model']==name and r['variant']==variant]:
                    mask=(ids['query_label']==row['target'])&(ids['query_donor']==row['donor'])
                    assert mask.sum()==row['cells']
                    for metric in ['purity15','purity50','centroid_margin']:
                        np.testing.assert_allclose(m[metric][mask].mean(),row[metric],atol=1e-12)
                    keys,counts=np.unique(ids['reference_label'][nn['indices'][mask,:15]],return_counts=True)
                    assert {str(k):int(v) for k,v in zip(keys,counts)}==row['neighbor_types']
                variants+=1
            units+=1;print('CELL_AUDITED',fold,name,flush=True)
    complete=sorted(folds)==[0,1,2,3]
    result={'status':'passed' if complete else 'partial_passed','units':units,'variants':variants,'independently_recomputed_neighbour_queries':sampled,
        'checks':['barcodes and donor exclusion','fixed reference counts','source hashes','saved embedding replay',
                  'direct-distance neighbour verification','gene contribution subtraction','coordinate rotation','per-cell and donor summaries']}
    (OUT/('AUDIT.json' if complete else 'PARTIAL_AUDIT.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folds',nargs='+',type=int,default=[0,1,2,3]);args=p.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(4):main(args.folds)
