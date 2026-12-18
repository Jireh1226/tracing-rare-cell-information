"""Read only metadata from public HDF5 using bounded, validated HTTP ranges."""
import io
import json
from pathlib import Path
import urllib.request
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
URL = 'https://atlas.fredhutch.org/data/nygc/multimodal/pbmc_multimodal.h5seurat'

class RangeFile(io.RawIOBase):
    def __init__(self):
        with urllib.request.urlopen(urllib.request.Request(URL, method='HEAD'), timeout=30) as r:
            self.size = int(r.headers['Content-Length'])
            self.etag = r.headers['ETag']
        self.position, self.bytes = 0, 0
        self.blocks = {}
        self.block_size = 256*1024
        self.budget = 64*1024**2
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position
    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position+offset if whence == 1 else self.size+offset
        if self.position < 0: raise ValueError('negative position')
        return self.position
    def readinto(self, buffer):
        data = self.read(len(buffer)); buffer[:len(data)] = data; return len(data)
    def read(self, size=-1):
        if size < 0: size = self.size-self.position
        end = min(self.position+size, self.size)
        pieces = []
        while self.position < end:
            start = (self.position//self.block_size)*self.block_size
            stop = min(start+self.block_size, self.size)-1
            if start not in self.blocks:
                if self.bytes+(stop-start+1) > self.budget:
                    raise RuntimeError('64 MiB metadata budget reached; no full data download')
                req = urllib.request.Request(URL, headers={'Range':f'bytes={start}-{stop}', 'If-Match':self.etag})
                with urllib.request.urlopen(req, timeout=45) as r:
                    assert r.status == 206
                    assert r.headers['Content-Range'] == f'bytes {start}-{stop}/{self.size}'
                    chunk = r.read(stop-start+2)
                assert len(chunk) == stop-start+1
                self.blocks[start] = chunk; self.bytes += len(chunk)
            offset = self.position-start
            amount = min(end-self.position, len(self.blocks[start])-offset)
            pieces.append(self.blocks[start][offset:offset+amount]); self.position += amount
        return b''.join(pieces)

def decoded(values):
    return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in values])

def read_column(node):
    if isinstance(node, h5py.Dataset):
        return decoded(node[:])
    levels = decoded(node['levels'][:])
    codes = node['values'][:].astype(int)
    assert (codes >= 1).all() and (codes <= len(levels)).all()
    return levels[codes-1]

def main():
    reader = RangeFile()
    with h5py.File(reader, 'r') as f:
        meta = f['meta.data']
        summary = {'url':URL, 'file_size':reader.size, 'etag':reader.etag,
                   'root_keys':list(f.keys()), 'metadata_keys':list(meta.keys())}
        columns = {}
        for name in ['donor','celltype.l1','celltype.l2','celltype.l3','orig.ident']:
            if name not in meta: continue
            columns[name] = read_column(meta[name])
            vals, counts = np.unique(columns[name], return_counts=True)
            summary[name] = dict(zip(vals.tolist(), counts.tolist()))
        if 'donor' in columns and 'celltype.l1' in columns:
            # Audit all supplied labels, not only a target selected for performance.
            summary['donor_by_l1'] = {d:{t:int(((columns['donor']==d)&(columns['celltype.l1']==t)).sum())
                                      for t in np.unique(columns['celltype.l1'])}
                                     for d in np.unique(columns['donor'])}
            summary['donor_by_l2'] = {d:{t:int(((columns['donor']==d)&(columns['celltype.l2']==t)).sum())
                                      for t in np.unique(columns['celltype.l2'])}
                                     for d in np.unique(columns['donor'])}
        summary['assays'] = {}
        for name, assay in f['assays'].items():
            description = {'keys':list(assay.keys())}
            if 'features' in assay:
                description['features'] = int(assay['features'].shape[0])
            summary['assays'][name] = description
        if 'cell.names' in f:
            cell_ids = decoded(f['cell.names'][:])
            summary['cells'] = len(cell_ids)
            summary['cell_id_examples'] = cell_ids[:5].tolist()
            assert len(set(cell_ids)) == len(cell_ids)
            np.savez_compressed(ROOT/'output/hao_metadata.npz', cell_id=cell_ids, **columns)
    summary['bytes_downloaded'] = reader.bytes
    (ROOT/'output/HAO_METADATA_AUDIT_v2.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
