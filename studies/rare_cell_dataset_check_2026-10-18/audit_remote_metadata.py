"""Read public BoneMarrowMap metadata with capped HTTP ranges, without full download.

No model fitting, outcome comparison, expression matrix or proposal edits.
Generated metadata/count artifacts stay beside this script.
"""
import io
import json
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
URL = "https://datasets.cellxgene.cziscience.com/2cf4ad28-177f-4326-ab49-c4cb012c295d.h5ad"
COLLECTION = "https://api.cellxgene.cziscience.com/curation/v1/collections/f6c50495-3361-40ed-a819-fb9644396ed9"


class RangeFile(io.RawIOBase):
    def __init__(self, url, block_size=262144, byte_cap=256 * 1024**2):
        self.url = url
        self.block_size = block_size
        self.byte_cap = byte_cap
        self.pos = 0
        self.bytes_fetched = 0
        self.requests = 0
        self.cache = OrderedDict()
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            self.size = int(r.headers["Content-Length"])
            self.etag = r.headers.get("ETag")
            self.last_modified = r.headers.get("Last-Modified")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos + offset if whence == 1 else self.size + offset)
        if self.pos < 0:
            raise ValueError("negative position")
        return self.pos

    def _block(self, block_id):
        if block_id in self.cache:
            self.cache.move_to_end(block_id)
            return self.cache[block_id]
        start = block_id * self.block_size
        end = min(self.size, start + self.block_size) - 1
        expected = end - start + 1
        if self.bytes_fetched + expected > self.byte_cap:
            raise RuntimeError("Metadata byte cap reached; refusing full download")
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    if r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                        raise RuntimeError("Server did not honor byte range; refusing body")
                    data = r.read(expected + 1)
                    if len(data) != expected:
                        raise RuntimeError("Truncated or oversized range response")
                break
            except (TimeoutError, OSError):
                if attempt == 2:
                    raise
                time.sleep(1)
        self.bytes_fetched += len(data)
        self.requests += 1
        self.cache[block_id] = data
        if len(self.cache) > 512:
            self.cache.popitem(last=False)
        if self.requests % 20 == 0:
            print(f"Fetched {self.bytes_fetched / 1024**2:.1f} MiB in {self.requests} ranges", flush=True)
        return data

    def read(self, size=-1):
        size = min(self.size - self.pos, size if size >= 0 else self.size - self.pos)
        if size <= 0:
            return b""
        pieces = []
        while size:
            block_id, offset = divmod(self.pos, self.block_size)
            data = self._block(block_id)
            n = min(size, len(data) - offset)
            pieces.append(data[offset:offset+n])
            self.pos += n
            size -= n
        return b"".join(pieces)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def simple(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def structure(obj):
    result = {"attributes": {k: simple(v) for k, v in obj.attrs.items()}}
    if isinstance(obj, h5py.Dataset):
        result.update(shape=list(obj.shape), dtype=str(obj.dtype))
    else:
        result["children"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                              if isinstance(v, h5py.Dataset) else {"group": True}
                              for k, v in obj.items()}
    return result


def main():
    with urllib.request.urlopen(COLLECTION, timeout=30) as r:
        catalog = json.load(r)
    (ROOT / "collection_metadata.json").write_text(json.dumps(catalog, indent=2))
    rf = RangeFile(URL)
    print(f"Remote file {rf.size:,} bytes; metadata-only cap {rf.byte_cap:,}", flush=True)
    with h5py.File(rf, "r") as f:
        print("Root keys:", list(f), flush=True)
        print("Observation columns:", list(f["obs"]), flush=True)
        # AnnData's public element reader loads obs only, not X, raw/X or embeddings.
        obs = ad.io.read_elem(f["obs"])
        print("Loaded observation metadata", obs.shape, flush=True)
        obs.to_csv(ROOT / "observations.csv.gz", compression="gzip")
        matrices = {k: structure(f[k]) for k in ["X", "raw/X", "var", "raw/var", "obsm"] if k in f}
        summary = {
            "scope": "Public metadata-only read; expression arrays not loaded; no fitting",
            "url": URL, "remote_file_bytes": rf.size, "etag": rf.etag,
            "last_modified": rf.last_modified, "obs_shape": list(obs.shape),
            "unique_cell_ids": bool(obs.index.is_unique), "columns": list(obs.columns),
            "matrix_structure": matrices,
            "metadata_value_counts": {},
        }
        for col in obs:
            n = obs[col].nunique(dropna=False)
            if n <= 400:
                summary["metadata_value_counts"][col] = {str(k): int(v) for k, v in obs[col].value_counts(dropna=False).items() if v}
        if "donor_id" in obs and "cell_type" in obs:
            pd.crosstab(obs["cell_type"], obs["donor_id"]).to_csv(ROOT / "cell_type_by_donor.csv")
        group_cols = [c for c in ["assay", "donor_id", "cell_type"] if c in obs]
        if group_cols:
            obs.groupby(group_cols, observed=True, dropna=False).size().rename("n").reset_index().to_csv(ROOT / "assay_donor_cell_type_counts.csv", index=False)
    summary["metadata_bytes_fetched"] = rf.bytes_fetched
    summary["range_requests"] = rf.requests
    (ROOT / "METADATA_SUMMARY.json").write_text(json.dumps(summary, indent=2, default=simple))
    print(json.dumps({k: v for k, v in summary.items() if k != "metadata_value_counts"}, indent=2, default=simple))
    for col, counts in summary["metadata_value_counts"].items():
        if any(x in col.lower() for x in ["donor", "sample", "study", "source", "dataset", "assay", "cell_type", "state", "sort"]):
            print(col, json.dumps(counts))


if __name__ == "__main__":
    main()
