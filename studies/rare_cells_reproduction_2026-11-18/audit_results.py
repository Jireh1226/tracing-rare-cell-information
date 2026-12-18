"""Independent saved-cluster score audit; does not import the fitting code."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'output'

def prefix_f1(groups, labels):
    # Recompute the maximum purity-ordered prefix using count arithmetic.
    table = []
    for cluster in sorted(set(groups)):
        size = int((groups == cluster).sum())
        tp = int(labels[groups == cluster].sum())
        table.append((tp/size, int(cluster), tp, size))
    table.sort(key=lambda t: (-t[0], t[1]))
    tp = np.cumsum([r[2] for r in table])
    size = np.cumsum([r[3] for r in table])
    return float(np.max(2*tp/(size+labels.sum())))

def main():
    result = json.loads((OUT/'RESULTS.json').read_text())
    lock = json.loads((OUT/'RUN_LOCK.json').read_text())
    for name, expected in lock['hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    data = np.load(OUT/'subset.npz')
    arrays = np.load(OUT/'replay_arrays.npz')
    assert len(data['cells']) == len(set(data['cells'])) == 307
    counts = data['counts']
    assert np.allclose(data['x'], np.log1p(counts/counts.sum(1,keepdims=True)*1e6))
    genes = list(data['genes'])
    def positive(g):
        return counts[:, genes.index(g)] > 0
    truths = {
        'gamma_delta': np.stack([positive(g) for g in
                         ['ENSG00000211695','ENSG00000211821','ENSG00000211829']]).sum(0) >= 2,
        'MAIT': np.stack([positive(g) for g in
                   ['ENSG00000144290','ENSG00000256553','ENSG00000062524']]).sum(0) >= 2,
        'CD8': positive('ENSG00000153563'), 'CD4': positive('ENSG00000010610')}
    assert len(result['runs']) == 30
    errors = []
    for row in result['runs']:
        s, i = row['seed'], row['iteration']
        clusters = arrays[f'seed{s}_iter{i}_clusters']
        embedding = arrays[f'seed{s}_iter{i}_embedding']
        assert clusters.shape == (307,) and embedding.shape == (307,20)
        assert np.isfinite(embedding).all()
        for name, truth in truths.items():
            assert np.array_equal(truth, data[name]) and np.array_equal(truth, arrays[name])
            error = abs(prefix_f1(clusters, truth)-row['F1'][name])
            assert error < 1e-12
            errors.append(error)
    for name in truths:
        differences = []
        for s in range(5):
            a = prefix_f1(arrays[f'seed{s}_iter5_clusters'], truths[name])
            b = prefix_f1(arrays[f'seed{s}_iter0_clusters'], truths[name])
            differences.append(a-b)
        assert np.allclose(differences, result['differences_SCA5_minus_PCA'][name])
        assert np.isclose(np.mean(differences), result['mean_differences'][name])
    audit = {'status':'passed', 'clusterings_checked':30, 'F1_scores_recomputed':len(errors),
             'max_absolute_F1_discrepancy':max(errors), 'source_hashes_unchanged':True,
             'expression_labels_and_normalization_recomputed':True,
             'scope':'Saved-result audit; not independent refitting or software parity'}
    (OUT/'RESULT_AUDIT.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit, indent=2))

if __name__ == '__main__':
    main()
