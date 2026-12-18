"""Download the public surface-protein counts for the Hao cells (GEO GSM5008738) into this folder
and align them with the study's T cells. Centred log-ratio per cell. Nothing in the study is written."""
import gzip
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
from scipy import io

from common import STUDY, OUT, meta

BASE = 'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM5008nnn/GSM5008738/suppl/GSM5008738_ADT_3P-'
DEST = STUDY / 'claude_review_20261118/data/hao_adt'


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    info = {}
    for name in ['barcodes.tsv.gz', 'features.tsv.gz', 'matrix.mtx.gz']:
        path = DEST / name
        if not path.exists():
            with urllib.request.urlopen(BASE + name, timeout=300) as r:
                data = r.read()
            path.write_bytes(data)
        info[name] = {'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        print('ADT file', name, info[name], flush=True)
    with gzip.open(DEST / 'barcodes.tsv.gz', 'rt') as f:
        cells = np.array(f.read().splitlines())
    with gzip.open(DEST / 'features.tsv.gz', 'rt') as f:
        feats = np.array([line.rstrip('\n').split('\t')[0] for line in f])
    with gzip.open(DEST / 'matrix.mtx.gz', 'rb') as f:
        m = io.mmread(f).tocsr()
    assert m.shape == (len(feats), len(cells)), (m.shape, len(feats), len(cells))
    lookup = {c: i for i, c in enumerate(cells)}
    ids = meta()['cell_id']
    missing = [c for c in ids if c not in lookup]
    assert not missing, (len(missing), missing[:3])
    x = np.asarray(m[:, [lookup[c] for c in ids]].T.todense(), dtype=np.float64)
    logx = np.log1p(x)
    clr = logx - logx.mean(1, keepdims=True)
    np.savez_compressed(OUT / 'hao_adt_tcells.npz', cell_id=ids, protein=feats, clr=clr.astype(np.float32),
                        counts_total=x.sum(1))
    info['cells'] = int(len(ids))
    info['proteins'] = feats.tolist()
    (OUT / 'ADT_DOWNLOAD.json').write_text(json.dumps(info, indent=1) + '\n')
    print('ADT_DONE', clr.shape, [p for p in feats if 'TCR' in p or 'CD161' in p], flush=True)


if __name__ == '__main__':
    main()
