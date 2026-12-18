"""Join verified public raw counts and annotations; no outcome-based filtering."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
from pathlib import Path
import gzip
import hashlib
import json
import numpy as np
from scipy import io, sparse
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data/hao_raw'
OUT = ROOT / 'output/hao'

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024**2), b''):
            h.update(b)
    return h.hexdigest()

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'DATA_AUDIT.json').exists():
        raise RuntimeError('Existing prepared data; refusing overwrite')
    meta = np.load(ROOT / 'output/hao_metadata.npz')
    with gzip.open(RAW / 'barcodes.tsv.gz', 'rt') as f:
        cells = np.array(f.read().splitlines())
    with gzip.open(RAW / 'features.tsv.gz', 'rt') as f:
        genes = np.array([line.rstrip('\n').split('\t') for line in f])
    assert len(set(cells)) == len(cells)
    assert set(cells) == set(meta['cell_id'])
    lookup = {c: i for i, c in enumerate(cells)}
    keep = np.isin(meta['celltype.l1'], ['CD4 T', 'CD8 T', 'other T'])
    assert keep.sum() == 73259
    rows = np.array([lookup[c] for c in meta['cell_id'][keep]])
    print('Reading raw Matrix Market counts', flush=True)
    with threadpool_limits(4), gzip.open(RAW / 'matrix.mtx.gz', 'rb') as f:
        matrix = io.mmread(f).tocsr().astype(np.float32)
    assert matrix.shape == (len(genes), len(cells))
    assert (matrix.data >= 0).all() and np.all(matrix.data == np.floor(matrix.data))
    x = matrix[:, rows].T.tocsr()
    del matrix
    totals = np.asarray(x.sum(axis=1)).ravel()
    assert (totals > 0).all()
    sparse.save_npz(OUT / 'raw_tcells.npz', x)
    x = x.multiply((1e6/totals)[:, None]).tocsr()
    x.data = np.log1p(x.data)
    sparse.save_npz(OUT / 'log_tcells.npz', x)
    np.savez_compressed(OUT / 'metadata.npz',
                       **{k: meta[k][keep] for k in meta.files},
                       gene_id=genes[:, 0], gene_symbol=genes[:, 1], total_counts=totals)
    counts = {d: {t: int(((meta['donor'][keep] == d) & (meta['celltype.l2'][keep] == t)).sum())
                  for t in ['MAIT', 'gdT']}
              for d in np.unique(meta['donor'])}
    audit = {'status': 'passed', 'cells': len(rows), 'genes': len(genes),
             'nnz': x.nnz, 'donor_target_counts': counts,
             'raw_sha256': {p.name: digest(p) for p in RAW.glob('*.gz')},
             'cell_metadata_sha256': digest(ROOT / 'output/hao_metadata.npz'),
             'normalization': 'log1p(raw / all-gene cell total * 1e6)',
             'source': 'GSM5008737 raw RNA, exact barcode join; no SCT expression'}
    (OUT / 'DATA_AUDIT.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit, indent=2), flush=True)

if __name__ == '__main__':
    main()
