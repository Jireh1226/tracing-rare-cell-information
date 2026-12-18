"""Training-only PCA numerical check using a more accurate randomized SVD.

Does not score labels or replace fitted models. Flag >0.1% relative reduction
in training reconstruction MSE, or <0.99 mean squared principal-angle cosine,
before interpreting a comparison as insensitive to numerical approximation.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(k,'4')
from pathlib import Path
import json
import time
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'output/hao'

def main():
    target = DATA/'PCA_OPTIMIZATION_AUDIT.json'
    if target.exists():
        raise RuntimeError('Existing numerical audit')
    meta = np.load(DATA/'metadata.npz')
    ci = {c:i for i,c in enumerate(meta['cell_id'])}
    gi = {g:i for i,g in enumerate(meta['gene_id'])}
    raw = sparse.load_npz(DATA/'log_tcells.npz')
    results = []
    start = time.monotonic()
    for fold in range(4):
        for seed in range(3):
            directory = DATA/f'readouts_fold{fold}'
            split = np.load(directory/f'split_seed{seed}.npz')
            rows = np.array([ci[c] for c in split['representation_cells']])
            cols = np.array([gi[g] for g in split['genes']])
            x = raw[rows][:,cols].toarray()
            old = np.load(directory/f'pca_seed{seed}.npz')
            ref = PCA(50,svd_solver='randomized',iterated_power=28,random_state=seed).fit(x)
            np.savez_compressed(directory/f'pca_numerical_reference_seed{seed}.npz',
                                components=ref.components_,mean=ref.mean_)
            x -= ref.mean_
            total = float(np.einsum('ij,ij->',x,x,dtype=np.float64))/len(x)
            for width in [20,50]:
                w, v = old['components'][:width], ref.components_[:width]
                p, q = x @ w.T, x @ v.T
                em = (total-float(np.einsum('ij,ij->',p,p,dtype=np.float64))/len(x))/len(cols)
                rm = (total-float(np.einsum('ij,ij->',q,q,dtype=np.float64))/len(x))/len(cols)
                overlap = float(np.linalg.norm(w @ v.T,'fro')**2/width)
                relative = (em-rm)/em
                result = {'fold':fold,'seed':seed,'width':width,'original_training_mse':em,
                    'reference_training_mse':rm,'relative_mse_improvement':relative,
                    'subspace_overlap':overlap,'flag':bool(relative>.001 or overlap<.99)}
                results.append(result)
                print(result,flush=True)
            del x
    target.write_text(json.dumps({'scope':'Training-only numerical sensitivity; no target labels used',
                                 'rows':results,'seconds':time.monotonic()-start},indent=2)+'\n')

if __name__=='__main__':
    with threadpool_limits(4):
        main()
