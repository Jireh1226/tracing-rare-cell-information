"""Cache approved HCA raw rows with bounded, version-checked HTTP reads.

Run from the isolated project root via scripts/run_jarvis_python.sh.
No labels are used for model fitting, and no model is trained here.
"""
import hashlib
import io
import json
import os
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path('/work/rare-cell-study')
URL = 'https://datasets.cellxgene.cziscience.com/2cf4ad28-177f-4326-ab49-c4cb012c295d.h5ad'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(obj, indent=2) + '\n')
    temp.replace(path)


class RangeFile(io.RawIOBase):
    def __init__(self, url, expected_etag, expected_size):
        self.url, self.pos = url, 0
        self.block_size = 1024**2
        self.cap = 900 * 1024**2
        self.bytes_fetched = self.requests = 0
        self.cache = OrderedDict()
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30) as r:
            self.size = int(r.headers['Content-Length'])
            self.etag = r.headers.get('ETag')
        if (self.etag, self.size) != (expected_etag, expected_size):
            raise RuntimeError('Source version changed; refusing to mix data versions')

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos + offset if whence == 1 else self.size + offset)
        if self.pos < 0:
            raise ValueError('negative seek')
        return self.pos

    def block(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        start = index * self.block_size
        end = min(start + self.block_size, self.size) - 1
        expected = end - start + 1
        if self.bytes_fetched + expected > self.cap:
            raise RuntimeError('Download cap exceeded; no full-atlas fallback')
        request = urllib.request.Request(self.url, headers={
            'Range': f'bytes={start}-{end}', 'If-Match': self.etag})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=45) as r:
                    if r.status != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end}/{self.size}':
                        raise RuntimeError('Server did not honor the exact byte range')
                    if r.headers.get('ETag') != self.etag:
                        raise RuntimeError('ETag changed during read')
                    result = r.read(expected + 1)
                    if len(result) != expected:
                        raise RuntimeError('Incorrect range length')
                break
            except (TimeoutError, OSError):
                if attempt == 2:
                    raise
                time.sleep(1)
        self.bytes_fetched += len(result)
        self.requests += 1
        self.cache[index] = result
        if len(self.cache) > 128:
            self.cache.popitem(last=False)
        return result

    def read(self, size=-1):
        size = min(self.size - self.pos, size if size >= 0 else self.size - self.pos)
        pieces = []
        while size > 0:
            index, offset = divmod(self.pos, self.block_size)
            block = self.block(index)
            n = min(size, len(block) - offset)
            pieces.append(block[offset:offset+n])
            self.pos += n
            size -= n
        return b''.join(pieces)

    def readinto(self, buffer):
        result = self.read(len(buffer))
        buffer[:len(result)] = result
        return len(result)


def main():
    if Path.cwd().resolve() != ROOT or ROOT.stat().st_uid != os.getuid():
        raise RuntimeError('Wrong workspace or owner')
    os.umask(0o077)
    raw = ROOT / 'data/raw'
    output = raw / 'hca_counts.npz'
    receipt = ROOT / 'manifests/raw_cache.json'
    if output.exists() or receipt.exists():
        if output.exists() and receipt.exists() and sha256(output) == json.loads(receipt.read_text())['counts_sha256']:
            print('Existing verified cache retained; no download.', flush=True)
            return
        raise RuntimeError('Partial final cache exists; inspect rather than overwrite')
    source = json.loads((raw / 'METADATA_SUMMARY.json').read_text())
    obs_all = pd.read_csv(raw / 'observations.csv.gz', index_col=0, low_memory=False)
    rows = np.flatnonzero((obs_all.Study == 'HCA_BM') & (obs_all.Sorting == 'Bulk') & (obs_all.assay == "10x 3' v2"))
    assert np.array_equal(rows, np.arange(96791))
    obs = obs_all.iloc[rows].copy()
    assert obs.index.is_unique and obs.donor_id.nunique() == 8
    genes = pd.read_csv(raw / 'gene_metadata.csv.gz', index_col=0)
    assert genes.index.is_unique and len(genes) == 27571
    obs.to_csv(raw / 'hca_observations.csv.gz', compression='gzip')
    chunks = raw / 'chunks'
    chunks.mkdir(exist_ok=True)
    rf = RangeFile(URL, source['etag'], source['remote_file_bytes'])
    start_time = time.monotonic()
    pieces = []
    records = []
    with h5py.File(rf, 'r') as f:
        group = f['raw/X']
        assert group.attrs['encoding-type'] == 'csr_matrix'
        assert list(group.attrs['shape']) == [263159, len(genes)]
        ptr = group['indptr'][:len(obs)+1]
        for start in range(0, len(obs), 2048):
            end = min(start + 2048, len(obs))
            path = chunks / f'rows_{start:06d}_{end:06d}.npz'
            record_path = path.with_suffix('.json')
            if path.exists() and record_path.exists():
                record = json.loads(record_path.read_text())
                assert record['etag'] == rf.etag and record['sha256'] == sha256(path)
                matrix = sparse.load_npz(path)
            else:
                lo, hi = int(ptr[start]), int(ptr[end])
                values = group['data'][lo:hi]
                columns = group['indices'][lo:hi].astype(np.int32)
                assert np.isfinite(values).all() and (values >= 0).all()
                assert np.equal(values, np.floor(values)).all()
                assert (columns >= 0).all() and (columns < len(genes)).all()
                assert values.max(initial=0) <= np.iinfo(np.int32).max
                matrix = sparse.csr_matrix((values.astype(np.int32), columns, ptr[start:end+1] - lo), shape=(end-start, len(genes)))
                matrix.sum_duplicates()
                matrix.eliminate_zeros()
                sparse.save_npz(path, matrix)
                record = {'start': start, 'end': end, 'etag': rf.etag, 'sha256': sha256(path), 'nnz': matrix.nnz}
                save_json(record_path, record)
            assert matrix.shape == (end-start, len(genes))
            assert (np.asarray(matrix.sum(axis=1)).ravel() > 0).all()
            pieces.append(matrix)
            records.append(record)
            print(json.dumps({'rows': end, 'bytes_fetched': rf.bytes_fetched, 'seconds': round(time.monotonic()-start_time, 1)}), flush=True)
    matrix = sparse.vstack(pieces, format='csr')
    sparse.save_npz(output, matrix)
    mito = genes.gene_symbols.fillna('').str.upper().str.startswith('MT-').to_numpy()
    library = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
    qc = pd.DataFrame({'library_size': library, 'detected_genes': np.diff(matrix.indptr),
                       'mitochondrial_fraction': np.asarray(matrix[:, mito].sum(axis=1)).ravel()/library}, index=obs.index)
    qc.to_csv(raw / 'hca_qc.csv.gz', compression='gzip')
    manifest = {'url': URL, 'etag': rf.etag, 'source_bytes': rf.size,
                'shape': list(matrix.shape), 'nnz': matrix.nnz, 'dtype': str(matrix.dtype),
                'counts_sha256': sha256(output), 'obs_sha256': sha256(raw/'hca_observations.csv.gz'),
                'genes_sha256': sha256(raw/'gene_metadata.csv.gz'), 'chunks': records,
                'network_bytes_this_attempt': rf.bytes_fetched, 'requests_this_attempt': rf.requests,
                'seconds': time.monotonic()-start_time, 'finite_nonnegative_integer_counts': True,
                'models_fitted': 0, 'target_cells': int((obs.AuthorCellType == 'cDC2').sum()),
                'reference_cells': int((obs.AuthorCellType == 'Pre-cDC').sum())}
    save_json(receipt, manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k != 'chunks'}), flush=True)


if __name__ == '__main__':
    main()
