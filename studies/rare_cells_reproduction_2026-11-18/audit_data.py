"""Audit public source and extract the prespecified annotated 307-cell subset."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
MARKERS = {
    'TRGV9': 'ENSG00000211695', 'TRDV2': 'ENSG00000211821',
    'TRDC': 'ENSG00000211829', 'SLC4A10': 'ENSG00000144290',
    'TRAV1-2': 'ENSG00000256553', 'LTK': 'ENSG00000062524',
    'CD8A': 'ENSG00000153563', 'CD4': 'ENSG00000010610',
}

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    source = ROOT/'data/HCA.UMIcounts.PBMC.complete.txt'
    assert source.stat().st_size == 242990936, 'Incomplete or different source file'
    annotation = ROOT/'data/Smart3.PBMC.annotated.txt'
    with annotation.open() as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    ids = [r['cellID'] for r in rows if r['clusterName'] == 'Cytotoxic T cells']
    assert len(ids) == len(set(ids)) == 307
    genes, values = [], []
    with source.open() as f:
        header = f.readline().rstrip('\n').split('\t')
        assert len(header) == len(set(header))
        assert set(ids) <= set(header)
        positions = [header.index(cell) + 1 for cell in ids]
        for line in f:
            fields = line.rstrip('\n').split('\t')
            assert len(fields) == len(header) + 1
            genes.append(fields[0])
            values.append([float(fields[i]) for i in positions])
    counts = np.array(values, dtype=np.float64).T
    assert np.isfinite(counts).all() and (counts >= 0).all()
    assert np.array_equal(counts, np.rint(counts))
    assert len(set(genes)) == len(genes)
    assert (counts.sum(1) > 0).all()
    marker_counts = {symbol: counts[:, genes.index(gene)]
                     for symbol, gene in MARKERS.items()}
    labels = {
        'gamma_delta': sum(marker_counts[s] > 0 for s in ['TRGV9','TRDV2','TRDC']) >= 2,
        'MAIT': sum(marker_counts[s] > 0 for s in ['SLC4A10','TRAV1-2','LTK']) >= 2,
        'CD8': marker_counts['CD8A'] > 0,
        'CD4': marker_counts['CD4'] > 0,
    }
    # All genes retained. Constant-zero columns have zero influence on distances.
    x = np.log1p(counts / counts.sum(1, keepdims=True) * 1e6)
    out = ROOT/'output'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'subset.npz', counts=counts, x=x,
                        genes=np.array(genes), cells=np.array(ids), **labels)
    report = {
        'status': 'passed', 'expression_sha256': sha(source),
        'annotations_sha256': sha(annotation), 'subset_sha256': sha(out/'subset.npz'),
        'source_bytes': source.stat().st_size, 'source_cell_count': len(header),
        'annotation_count': len(rows), 'subset_cells': len(ids), 'genes': len(genes),
        'expressed_genes': int((counts.sum(0) > 0).sum()),
        'subset_rule': "original clusterName exactly 'Cytotoxic T cells'",
        'annotation_columns': list(rows[0]), 'marker_mapping': MARKERS,
        'marker_positive_cells': {s: int((v > 0).sum()) for s,v in marker_counts.items()},
        'label_counts': {s: int(v.sum()) for s,v in labels.items()},
        'labels_are_exclusive': False,
        'normalization': 'log1p(UMI counts / per-cell all-gene UMI total * 1e6)',
        'limitations': [
            'No donor identifier in supplied annotation; this stage is transductive.',
            'UMI matrix chosen before outcomes; paper says log TPM without naming count file.',
            'Expression-derived labels are not independent cell-type measurements.',
            'Zero-positive-count expression threshold is an explicit interpretation of expressed.',
            'Original annotations define subset; no target label informs gene selection or fits.',
        ],
    }
    (out/'DATA_AUDIT.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
