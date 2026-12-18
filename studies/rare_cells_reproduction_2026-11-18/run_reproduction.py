"""Independent paper/software-aligned SCA clustering reproduction. CPU only."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import hashlib
import importlib.metadata
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import time
import numpy as np
from scipy import sparse
from scipy.special import log_ndtr
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.neighbors import NearestNeighbors
import anndata as ad
import scanpy as sc

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'output'

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def logp_sign(ranks, neighborhoods):
    n, g = ranks.shape
    m, k = neighborhoods.shape
    a = sparse.csr_matrix((np.ones(m*k),
         (np.repeat(np.arange(m), k), neighborhoods.ravel())), shape=(m, n))
    # U minus its null mean simplifies to ranksum minus k*(n+1)/2.
    z = (a @ ranks - k*(n+1)/2) / math.sqrt(k*(n-k)*(n+1)/12)
    return np.minimum(0, math.log(2)+log_ndtr(-np.abs(z))), np.sign(z)

def scores(logp, signs, exponent):
    with np.errstate(divide='ignore'):
        p = np.exp(np.maximum(logp, np.log(np.finfo(float).tiny)))
        corrected = -np.expm1(exponent*np.log1p(-p))
        out = -np.log(np.maximum(corrected, np.finfo(float).tiny))*signs
    assert np.isfinite(out).all()
    return out

def estimate_tests(ranks, seed):
    rng = np.random.RandomState(seed)
    draws = rng.choice(len(ranks), size=(1000, 15), replace=True)
    minimum = []
    for start in range(0, len(draws), 32):
        lp, _ = logp_sign(ranks, draws[start:start+32])
        minimum.extend(np.exp(lp.min(1)))
    minimum = np.sort(minimum)
    x = -np.log1p(-np.minimum(minimum, 1-np.finfo(float).eps))
    y = -np.log1p(-np.arange(len(x))/len(x))
    assert np.isfinite(x).all() and x@x > 0
    return max(1, math.ceil(float(x@y/(x@x))))

def greedy_f1(clusters, target):
    ids = np.unique(clusters)
    order = sorted(ids, key=lambda c: (-target[clusters == c].mean(), int(c)))
    selected = np.zeros(len(target), bool)
    best = 0.
    for c in order:
        proposed = selected | (clusters == c)
        value = 2*np.sum(proposed & target)/(proposed.sum()+target.sum())
        if value <= best:
            break
        selected, best = proposed, float(value)
    return best

def cluster(embedding, seed):
    obj = ad.AnnData(np.asarray(embedding, dtype=np.float64))
    sc.pp.neighbors(obj, n_neighbors=15, use_rep='X', metric='euclidean',
                    random_state=seed, transformer='sklearn')
    sc.tl.leiden(obj, resolution=1., random_state=seed, flavor='leidenalg',
                 n_iterations=-1, directed=True)
    return obj.obs['leiden'].astype(int).to_numpy()

def tests():
    truth = np.array([1,1,0,0], bool)
    assert greedy_f1(np.array([0,0,1,1]), truth) == 1
    assert np.isclose(greedy_f1(np.zeros(4,int), truth), 2/3)
    const = rankdata(np.ones((30,3)), axis=0)
    lp, signs = logp_sign(const, np.arange(16)[None,:])
    assert np.allclose(scores(lp, signs, 20), 0)
    lp = np.log(np.array([[.01,.1,.9]]))
    assert np.all(scores(lp, np.ones_like(lp), 20) <= scores(lp, np.ones_like(lp), 2))

def main():
    tests()
    assert json.loads((OUT/'DATA_AUDIT.json').read_text())['status'] == 'passed'
    if (OUT/'RESULTS.json').exists():
        raise RuntimeError('Existing results: refuse overwrite')
    data = np.load(OUT/'subset.npz')
    x = data['x']
    assert len(x) == 307 and np.isfinite(x).all()
    labels = {name: data[name] for name in ['gamma_delta','MAIT','CD8','CD4']}
    assert all(0 < v.sum() < len(x) for v in labels.values())
    lock = {'utc': datetime.now(timezone.utc).isoformat(),
            'hashes': {str(p.relative_to(ROOT)): digest(p) for p in
                       [Path(__file__), ROOT/'EXECUTABLE_SPEC.md', ROOT/'PLAN.md', OUT/'subset.npz']},
            'versions': {n: importlib.metadata.version(n) for n in
                         ['numpy','scipy','scikit-learn','scanpy','anndata','igraph','leidenalg']},
            'seeds': list(range(5)), 'implementation_tests': 'passed'}
    (OUT/'RUN_LOCK.json').write_text(json.dumps(lock, indent=2)+'\n')
    ranks = rankdata(x, axis=0, method='average')
    results, arrays = [], {}
    start = time.monotonic()
    for seed in range(5):
        pca = PCA(n_components=20, svd_solver='arpack', random_state=seed).fit(x)
        embedding = pca.transform(x)
        exponent = estimate_tests(ranks, seed)
        for iteration in range(6):
            if iteration:
                nn = NearestNeighbors(n_neighbors=15, metric='euclidean',
                                      algorithm='brute', n_jobs=1).fit(embedding)
                neighbors = nn.kneighbors(return_distance=False)
                hood = np.column_stack([np.arange(len(x)), neighbors])
                lp, signs = logp_sign(ranks, hood)
                surprise = scores(lp, signs, exponent)
                model = PCA(n_components=20, svd_solver='arpack', random_state=seed).fit(surprise)
                assert np.allclose(model.components_ @ model.components_.T, np.eye(20), atol=1e-7)
                embedding = x @ model.components_.T
            clusters = cluster(embedding, seed)
            row = {'seed': seed, 'iteration': iteration,
                   'method': 'PCA' if iteration == 0 else f'SCA_{iteration}',
                   'effective_tests': exponent if iteration else None,
                   'clusters': len(np.unique(clusters)),
                   'F1': {name: greedy_f1(clusters, y) for name,y in labels.items()},
                   'AMI': {name: float(adjusted_mutual_info_score(y, clusters)) for name,y in labels.items()},
                   'elapsed_seconds': time.monotonic()-start}
            results.append(row)
            arrays[f'seed{seed}_iter{iteration}_clusters'] = clusters
            arrays[f'seed{seed}_iter{iteration}_embedding'] = embedding.copy()
            (OUT/'PROGRESS.json').write_text(json.dumps(results, indent=2)+'\n')
            print(json.dumps(row), flush=True)
    differences = {name: [next(r['F1'][name] for r in results if r['seed']==s and r['iteration']==5)
                         - next(r['F1'][name] for r in results if r['seed']==s and r['iteration']==0)
                         for s in range(5)] for name in labels}
    passed = all(np.mean(differences[name]) > 0 for name in ['gamma_delta','MAIT'])
    np.savez_compressed(OUT/'replay_arrays.npz', **arrays, **labels)
    report = {'directional_reproduction_passed': bool(passed),
              'differences_SCA5_minus_PCA': differences,
              'mean_differences': {k:float(np.mean(v)) for k,v in differences.items()},
              'runs': results, 'wall_seconds': time.monotonic()-start,
              'scope': 'Transductive, independent implementation; not held-out generalization or exact software replication'}
    (OUT/'RESULTS.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='runs'}, indent=2))

if __name__ == '__main__':
    main()
