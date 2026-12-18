"""Prepare the primary HCA subset from a local copy of the study's BoneMarrowMap asset."""
import argparse
import json
import os
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parents[1]/"studies/rare_cells_execution_2026-11-14"
sys.path.insert(0, str(STUDY/"scripts"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path,help="Local BoneMarrowMap h5ad, see docs/REPRODUCTION.md")
    p.add_argument("--out",type=Path,required=True,help="New private working directory")
    a = p.parse_args()
    if not __debug__:
        p.error("Keep assertions enabled to verify inputs")
    receipt = json.loads((STUDY/"raw_cache.json").read_text())
    if a.source.stat().st_size != receipt["source_bytes"]:
        p.error("The size differs from the recorded CELLxGENE release. Check the asset ID.")
    import h5py
    import numpy as np
    from scipy import sparse
    from anndata.experimental import read_elem
    import prepare_data
    from build_raw_cache import save_json, sha256
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    raw = root/"data/raw"
    raw.mkdir(parents=True)
    (root/"data/processed").mkdir()
    (root/"manifests").mkdir()
    with h5py.File(a.source, "r") as f:
        obs = read_elem(f["obs"])
        genes = read_elem(f["raw/var"])
        rows = np.flatnonzero((obs.Study == "HCA_BM") & (obs.Sorting == "Bulk") & (obs.assay == "10x 3' v2"))
        np.testing.assert_array_equal(rows, np.arange(96791))
        obs = obs.iloc[rows].copy()
        assert obs.index.is_unique and obs.donor_id.nunique() == 8 and (obs.AuthorCellType=="cDC2").sum()==2580
        assert len(genes) == 27571 and genes.index.is_unique
        obs.to_csv(raw/"hca_observations.csv.gz")
        genes.to_csv(raw/"gene_metadata.csv.gz")
        g = f["raw/X"]
        assert g.attrs["encoding-type"] == "csr_matrix" and list(g.attrs["shape"]) == [263159, len(genes)]
        ptr = g["indptr"][:len(rows)+1]
        parts = []
        for start in range(0, len(rows), 2048):
            stop = min(start+2048, len(rows))
            lo, hi = map(int, (ptr[start], ptr[stop]))
            values = g["data"][lo:hi]
            cols = g["indices"][lo:hi].astype(np.int32)
            assert np.isfinite(values).all() and np.array_equal(values,np.floor(values))
            assert (values >= 0).all() and values.max(initial=0) <= np.iinfo(np.int32).max
            assert (cols >= 0).all() and (cols < len(genes)).all()
            x = sparse.csr_matrix((values.astype(np.int32), cols, ptr[start:stop+1]-lo),
                                  shape=(stop-start,len(genes)))
            x.sum_duplicates()
            x.eliminate_zeros()
            assert (x.sum(axis=1) > 0).all()
            parts.append(x)
    counts = sparse.vstack(parts,format="csr")
    assert list(counts.shape)==receipt["shape"] and counts.nnz==receipt["nnz"]
    sparse.save_npz(raw/"hca_counts.npz",counts)
    del parts, counts
    digest = sha256(raw/"hca_counts.npz")
    # A different npz compressor can produce different bytes.
    if digest != receipt["counts_sha256"]:
        raise RuntimeError("Count archive hash differs from the recorded run. Check the input release and compression environment before continuing.")
    save_json(root/"manifests/raw_cache.json",{"counts_sha256":digest,"url":receipt["url"]})
    prepare_data.ROOT = root
    os.chdir(root)
    prepare_data.main()
    expected = json.loads((STUDY/"preparation.json").read_text())["folds"]
    actual = json.loads((root/"manifests/preparation.json").read_text())["folds"]
    assert len(expected)==len(actual)==3
    for ref, new in zip(expected, actual):
        for field in ("train_donors","validation_donors","test_donors","preprocessing_count"):
            if new[field]!=ref[field]:
                raise ValueError(f"Fold {new['fold']} mismatch in {field}")
        for label in ("cDC2","Pre-cDC"):
            assert new["panels"][label]["indices"] == ref["panels"][label]["indices"]
            assert [g["id"] for g in new["panels"][label]["genes"]] == [g["id"] for g in ref["panels"][label]["genes"]]
    print("Verified donor splits and marker panels against all three archived folds.")


if __name__ == "__main__":
    main()
