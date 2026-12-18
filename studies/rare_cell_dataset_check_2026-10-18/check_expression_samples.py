"""Bounded load/schema check of sparse expression rows; no model fitting.

Reads 16 real rows from two candidate sources. This is not full biological QC.
"""
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import anndata as ad
from audit_remote_metadata import RangeFile, URL

ROOT = Path(__file__).resolve().parent
obs = pd.read_csv(ROOT / "observations.csv.gz", index_col=0, low_memory=False)
positions = []
for source in ["HCA_BM", "Oetjen2018"]:
    for ct in ["hematopoietic stem cell", "hematopoietic multipotent progenitor cell", "CD14-positive monocyte", "naive thymus-derived CD4-positive, alpha-beta T cell"]:
        ix = np.flatnonzero((obs.Study == source) & (obs.cell_type == ct))
        positions.extend([int(ix[0]), int(ix[-1])])
rf = RangeFile(URL, byte_cap=64 * 1024**2)
rows = []
with h5py.File(rf, "r") as f:
    var = ad.io.read_elem(f["raw/var"])
    var.to_csv(ROOT / "gene_metadata.csv.gz", compression="gzip")
    for row in positions:
        item = {"row": row, "cell_id": str(obs.index[row]), "source": str(obs.iloc[row].Study), "cell_type": str(obs.iloc[row].cell_type)}
        for key in ["X", "raw/X"]:
            g = f[key]
            assert g.attrs["encoding-type"] == "csr_matrix"
            start, end = map(int, g["indptr"][row:row+2])
            values = g["data"][start:end]
            indices = g["indices"][start:end]
            item[key] = {"stored_entries": len(values), "positive_entries": int((values>0).sum()), "finite": bool(np.isfinite(values).all()), "nonnegative": bool((values>=0).all()), "integer_values": bool(np.equal(values, np.floor(values)).all()), "sum": float(values.sum()), "min": float(values.min()), "max": float(values.max()), "column_indices_in_range": bool(((indices>=0) & (indices<len(var))).all())}
        rows.append(item)
        print(json.dumps(item), flush=True)
summary = {"scope": "16 sparse rows sampled by source and cell type; raw/X and X values inspected; no full matrix or embeddings loaded; no fitting", "url": URL, "etag": rf.etag, "gene_count": len(var), "unique_gene_ids": bool(var.index.is_unique), "gene_columns": list(var.columns), "metadata_and_expression_bytes_fetched": rf.bytes_fetched, "range_requests": rf.requests, "rows": rows, "qc_metadata_by_source": {}}
for source, g in obs.groupby("Study"):
    summary["qc_metadata_by_source"][str(source)] = {"cells":len(g), "nFeature_RNA":g.nFeature_RNA.describe().to_dict(), "nCount_RNA":g.nCount_RNA.describe().to_dict(), "nFeature_below_500":int((g.nFeature_RNA<500).sum())}
(ROOT / "EXPRESSION_SAMPLE_CHECK.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k:v for k,v in summary.items() if k != "rows"}, indent=2))
