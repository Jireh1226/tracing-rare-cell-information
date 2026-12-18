"""Execute ELIGIBILITY_PLAN.txt without fitting models or editing the proposal."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t

from audit_remote_metadata import RangeFile, URL

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "eligibility"
TARGETS = ["cDC2", "Early GMP"]
SEEDS = [17, 29, 43, 53, 71]


def digest(values):
    return hashlib.sha256("\n".join(map(str, sorted(values))).encode()).hexdigest()


def allocate(total, capacities):
    """Largest-remainder allocation; deterministic sorted-key tie break."""
    keys = sorted(capacities)
    cap = np.array([capacities[key] for key in keys], dtype=int)
    assert 0 <= total <= cap.sum()
    ideal = total * cap / cap.sum()
    result = np.floor(ideal).astype(int)
    order = sorted(range(len(keys)), key=lambda i: (-(ideal[i] - result[i]), keys[i]))
    for i in order[:total - int(result.sum())]:
        result[i] += 1
    assert int(result.sum()) == total and np.all(result <= cap)
    return dict(zip(keys, result.tolist()))


def reserve(rows, obs, n, seed):
    """Disjoint allocation by donor/type, sampled without replacement."""
    groups = {}
    rows = np.asarray(sorted(rows))
    for row, donor, label in zip(rows, obs.donor_id.to_numpy()[rows], obs.AuthorCellType.to_numpy()[rows]):
        groups.setdefault((donor, label), []).append(int(row))
    quotas = allocate(n, {key: len(value) for key, value in groups.items()})
    rng = np.random.default_rng(seed)
    chosen = []
    for key in sorted(groups):
        chosen.extend(rng.permutation(groups[key])[:quotas[key]].tolist())
    assert len(chosen) == n and len(set(chosen)) == n
    return sorted(chosen)


def setup():
    obs = pd.read_csv(ROOT / "observations.csv.gz", index_col=0, low_memory=False)
    hca_mask = (obs.Study == "HCA_BM") & (obs.Sorting == "Bulk") & (obs.assay == "10x 3' v2")
    rows = np.flatnonzero(hca_mask)
    assert np.array_equal(rows, np.arange(96791)), "Remote prefix assumptions changed"
    obs = obs.iloc[rows].copy()
    genes = pd.read_csv(ROOT / "gene_metadata.csv.gz", index_col=0)
    folds = json.loads((ROOT / "INDEPENDENT_COUNT_SPLIT_RESULTS.json").read_text())["HCA_BM"]["folds"]
    keys = sorted(set(zip(obs.donor_id, obs.AuthorCellType)))
    key_lookup = {key: i for i, key in enumerate(keys)}
    codes = np.array([key_lookup[key] for key in zip(obs.donor_id, obs.AuthorCellType)])
    manifests = []
    for ti, target in enumerate(TARGETS):
        for fi, fold in enumerate(folds):
            train = np.flatnonzero(obs.donor_id.isin(fold["train"]))
            pos = train[obs.iloc[train].AuthorCellType.to_numpy() == target]
            neg = train[obs.iloc[train].AuthorCellType.to_numpy() != target]
            chosen = reserve(pos, obs, 100, 44100 + ti * 1000 + fi)
            chosen += reserve(neg, obs, 400, 44500 + ti * 1000 + fi)
            chosen = sorted(chosen)
            assert set(obs.iloc[chosen].donor_id) <= set(fold["train"])
            manifests.append({"target": target, "fold": fi,
                              "train": fold["train"], "validation": fold["validation"], "test": fold["test"],
                              "probe_rows": chosen, "probe_ids": obs.index[chosen].tolist(),
                              "probe_sha256": digest(obs.index[chosen])})
    return obs, genes, folds, keys, codes, manifests


def read_expression(obs, genes, keys, codes, manifests):
    OUT.mkdir(exist_ok=True)
    probe_rows = np.array(sorted({row for m in manifests for row in m["probe_rows"]}))
    (OUT / "probe_manifests.json").write_text(json.dumps(manifests, indent=2) + "\n")
    source = json.loads((ROOT / "METADATA_SUMMARY.json").read_text())
    rf = RangeFile(URL, block_size=1024**2, byte_cap=768 * 1024**2)
    assert rf.etag == source["etag"] and rf.size == source["remote_file_bytes"]
    # The range cache is bounded by the inherited reader's 512-block limit.
    ng = len(genes)
    sums = np.zeros((len(keys), ng), dtype=np.float64)
    detection = np.zeros((len(keys), ng), dtype=np.float64)
    counts = np.bincount(codes, minlength=len(keys))
    qc = np.zeros((len(obs), 4), dtype=np.float64)
    symbols = genes.gene_symbols.fillna("").astype(str)
    mito = symbols.str.upper().str.startswith("MT-").to_numpy()
    probes = []
    start_time = time.monotonic()
    with h5py.File(rf, "r") as file:
        group = file["raw/X"]
        assert group.attrs["encoding-type"] == "csr_matrix"
        assert list(group.attrs["shape"]) == [263159, ng]
        ptr = group["indptr"][:len(obs) + 1]
        for start in range(0, len(obs), 2048):
            end = min(start + 2048, len(obs))
            lo, hi = int(ptr[start]), int(ptr[end])
            values = group["data"][lo:hi]
            columns = group["indices"][lo:hi].astype(np.int32)
            assert np.isfinite(values).all() and (values >= 0).all()
            assert np.equal(values, np.floor(values)).all()
            assert (columns >= 0).all() and (columns < ng).all()
            raw = sparse.csr_matrix((values, columns, ptr[start:end + 1] - lo), shape=(end-start, ng))
            raw.sum_duplicates()
            raw.eliminate_zeros()
            lib = np.asarray(raw.sum(axis=1)).ravel().astype(float)
            assert (lib > 0).all()
            qc[start:end, 0] = lib
            qc[start:end, 1] = np.diff(raw.indptr)
            qc[start:end, 2] = np.asarray(raw[:, mito].sum(axis=1)).ravel() / lib
            qc[start:end, 3] = np.asarray(raw.max(axis=1).toarray()).ravel() / lib
            norm = raw.astype(np.float64)
            norm.data *= np.repeat(10000.0 / lib, np.diff(norm.indptr))
            np.log1p(norm.data, out=norm.data)
            membership = sparse.csr_matrix((np.ones(end-start), (codes[start:end], np.arange(end-start))), shape=(len(keys), end-start))
            sums += (membership @ norm).toarray()
            present = raw.copy()
            present.data = np.ones_like(present.data)
            detection += (membership @ present).toarray()
            pick = probe_rows[(probe_rows >= start) & (probe_rows < end)] - start
            if len(pick):
                probes.append(norm[pick].copy())
            print(json.dumps({"rows_processed": end, "rows_total": len(obs), "bytes_fetched": rf.bytes_fetched,
                              "seconds": round(time.monotonic()-start_time, 1)}), flush=True)
    probe_matrix = sparse.vstack(probes, format="csr")
    assert probe_matrix.shape == (len(probe_rows), ng)
    np.savez_compressed(OUT / "expression_aggregates.npz", sums=sums, detection=detection, counts=counts,
                        qc=qc, probe_rows=probe_rows, codes=codes)
    sparse.save_npz(OUT / "probe_log_expression.npz", probe_matrix)
    provenance = {"url": URL, "etag": rf.etag, "bytes_fetched": rf.bytes_fetched, "range_requests": rf.requests,
                  "elapsed_seconds": time.monotonic()-start_time, "cells": len(obs), "genes": ng,
                  "groups": [list(key) for key in keys], "raw_values_finite_nonnegative_integer": True,
                  "raw_counts_only": True, "no_model_fit": True,
                  "metadata_sha256": hashlib.sha256((ROOT / "observations.csv.gz").read_bytes()).hexdigest()}
    (OUT / "expression_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0, "min": None, "p10": None, "median": None, "p90": None, "max": None}
    return {"n": int(len(values)), "min": float(values.min()), "p10": float(np.quantile(values, .1)),
            "median": float(np.median(values)), "p90": float(np.quantile(values, .9)), "max": float(values.max())}


def sampling_audit(obs, manifest, n):
    train_rows = np.flatnonzero(obs.donor_id.isin(manifest["train"]))
    remaining = np.setdiff1d(train_rows, manifest["probe_rows"])
    target = manifest["target"]
    pos = remaining[obs.iloc[remaining].AuthorCellType.to_numpy() == target]
    neg = remaining[obs.iloc[remaining].AuthorCellType.to_numpy() != target]
    if len(pos) < n // 20 or len(neg) < n * 199 // 200:
        return {"N": n, "feasible": False, "available_target": len(pos), "available_other": len(neg)}
    result = {"N": n, "feasible": True, "target_at_005": n // 200, "target_at_05": n // 20,
              "spare_target_after_high": len(pos)-n//20, "checks": []}
    groups = {}
    for row, donor, label in zip(remaining, obs.donor_id.to_numpy()[remaining], obs.AuthorCellType.to_numpy()[remaining]):
        groups.setdefault((donor, label), []).append(int(row))
    for seed in SEEDS:
        # Separate fixed stratified quotas; nested draws via shared per-group permutation.
        rng = np.random.default_rng(seed + 1000 * manifest["fold"])
        ordered = {key: rng.permutation(rows) for key, rows in sorted(groups.items())}
        positive_high = allocate(n//20, {key:len(rows) for key,rows in groups.items() if key[1]==target})
        positive_low = allocate(n//200, positive_high)
        negative_low = allocate(n-n//200, {key:len(rows) for key,rows in groups.items() if key[1]!=target})
        negative_high = allocate(n-n//20, negative_low)
        draws = []
        for positive_count, pc, nc in [(n//200, positive_low, negative_low), (n//20, positive_high, negative_high)]:
            pick = np.concatenate([ordered[key][:value] for key,value in {**pc, **nc}.items()])
            ps = set(pick[obs.iloc[pick].AuthorCellType.to_numpy()==target])
            ns = set(pick)-ps
            assert len(pick)==n and len(set(pick))==n
            assert not set(pick)&set(manifest["probe_rows"])
            assert set(obs.iloc[pick].donor_id) <= set(manifest["train"])
            assert len(ps)==positive_count and set(obs.iloc[list(ps)].donor_id)==set(manifest["train"])
            draws.append((ps, ns))
        nested_pos = draws[0][0] <= draws[1][0]
        nested_neg = draws[1][1] <= draws[0][1]
        assert nested_pos and nested_neg
        result["checks"].append({"seed":seed,"target_nested":nested_pos,"background_nested":nested_neg,
                                 "target_donor_coverage":True,
                                 "low_sha256":digest(obs.index[sorted(draws[0][0]|draws[0][1])]),
                                 "high_sha256":digest(obs.index[sorted(draws[1][0]|draws[1][1])])})
    return result


def analyze(obs, genes, keys, codes, manifests):
    with np.load(OUT / "expression_aggregates.npz") as archive:
        arrays = {key: archive[key] for key in archive.files}
    probes = sparse.load_npz(OUT / "probe_log_expression.npz")
    row_lookup = {int(row): i for i,row in enumerate(arrays["probe_rows"])}
    group_lookup = {key:i for i,key in enumerate(keys)}
    symbols = genes.gene_symbols.fillna("").astype(str).to_numpy()
    allowed = ~pd.Series(symbols).str.upper().str.match(r"^(MT-|RPL|RPS)").to_numpy()
    results = []
    cycle_genes = {"MKI67","TOP2A","PCNA","MCM2","MCM3","MCM4","MCM5","MCM6","MCM7","TYMS","UBE2C","CDK1","CCNB1","CCNB2","CENPF","BIRC5","STMN1","PCLAF"}
    for m in manifests:
        probe_set = set(m["probe_rows"])
        sub = probes[[row_lookup[row] for row in m["probe_rows"]]]
        mem = sparse.csr_matrix((np.ones(len(m["probe_rows"])), (codes[m["probe_rows"]],np.arange(len(m["probe_rows"])))), shape=(len(keys),len(m["probe_rows"])))
        sums = arrays["sums"] - (mem @ sub).toarray()
        binary = sub.copy()
        binary.data[:] = 1
        detect = arrays["detection"] - (mem @ binary).toarray()
        counts = arrays["counts"] - np.bincount(codes[m["probe_rows"]],minlength=len(keys))
        assert (counts>=0).all() and detect.min()>=0
        train = m["train"]
        target = m["target"]
        types = sorted({label for donor,label in keys if donor in train})
        candidates = [label for label in types if label!=target and all((donor,label) in group_lookup and counts[group_lookup[(donor,label)]]>=20 for donor in train)]
        target_rows = [group_lookup[(donor,target)] for donor in train]
        mean_t = sums[target_rows] / counts[target_rows,None]
        expressed = sums[[i for i,(donor,_) in enumerate(keys) if donor in train]].sum(axis=0)>0
        use = allowed & expressed
        target_mean = mean_t.mean(axis=0)[use]
        similarities = []
        for label in candidates:
            indices = [group_lookup[(donor,label)] for donor in train]
            vector = (sums[indices]/counts[indices,None]).mean(axis=0)[use]
            cosine = float(vector @ target_mean / (np.linalg.norm(vector)*np.linalg.norm(target_mean)))
            similarities.append((label,cosine))
        similarities.sort(key=lambda pair:(-pair[1],pair[0]))
        reference = similarities[0][0]
        ref_rows = [group_lookup[(donor,reference)] for donor in train]
        mean_r = sums[ref_rows]/counts[ref_rows,None]
        difference = mean_t-mean_r
        panels = {}
        for label,delta,indices in [("target",difference,target_rows),("reference",-difference,ref_rows)]:
            det = detect[indices]/counts[indices,None]
            eligible = np.flatnonzero(use & (delta>0).all(axis=0) & (det>=.1).all(axis=0))
            med = np.median(delta,axis=0)
            ranked = sorted(eligible,key=lambda j:(-med[j],str(genes.index[j])))[:20]
            panels[label] = {"eligible_gene_count":len(eligible), "passes_existing_minimum_two":len(ranked)>=2,
                             "genes":[{"id":str(genes.index[j]),"symbol":str(symbols[j]),"median_difference":float(med[j]),
                                       "minimum_donor_detection":float(det[:,j].min()),"cycle_flag":str(symbols[j]) in cycle_genes} for j in ranked]}
        row = {"target":target,"fold":m["fold"],"train":train,"validation":m["validation"],"test":m["test"],
               "reference":reference,"top_reference_cosines":similarities[:5],"panels":panels,
               "probe_target":int((obs.iloc[m["probe_rows"]].AuthorCellType==target).sum()),
               "probe_reference":int((obs.iloc[m["probe_rows"]].AuthorCellType==reference).sum()),
               "probe_fixed_sha256":m["probe_sha256"],"by_donor":{},"sampling":[]}
        for donor in sorted(obs.donor_id.unique()):
            stats = {}
            for label in [target,reference]:
                ix = np.flatnonzero((obs.donor_id==donor)&(obs.AuthorCellType==label))
                stats[label] = {"n":len(ix),"library_size":summarize(arrays["qc"][ix,0]),
                                "detected_genes":summarize(arrays["qc"][ix,1]),"mitochondrial_fraction":summarize(arrays["qc"][ix,2]),
                                "scrublet_score":summarize(obs.iloc[ix].scrublet_scores),
                                "cell_cycle_counts":obs.iloc[ix].CyclePhase.value_counts().astype(int).to_dict(),
                                "probe_n":sum(i in probe_set for i in ix)}
            row["by_donor"][donor] = stats
        for n in ([10000,15000,20000] if target=="cDC2" else [6000,8000,9000]):
            row["sampling"].append(sampling_audit(obs,m,n))
        results.append(row)
        print(json.dumps({"target":target,"fold":m["fold"],"reference":reference,
                          "target_markers": [g["symbol"] for g in panels["target"]["genes"]],
                          "reference_markers": [g["symbol"] for g in panels["reference"]["genes"]],
                          "probe_reference":row["probe_reference"]}),flush=True)
    factor = float(t.ppf(.975,4)/np.sqrt(5))
    report = {"status":"Eligibility assessment only; no model fit or proposal change", "source_cells":len(obs),"genes":len(genes),
              "folds":results,"precision":{"five_seed_95_halfwidth_multiplier":factor,
              "assumed_seed_SD_to_halfwidth":{str(s):factor*s for s in [.001,.005,.01,.02,.05]},
              "note":"Assumptions, not empirical geometry variance or a power certificate"},
              "raw_integrity":{"all_library_sizes_positive":bool((arrays['qc'][:,0]>0).all()),
              "all_detected_genes_positive":bool((arrays['qc'][:,1]>0).all()),
              "raw_library_equals_metadata_fraction":float(np.isclose(arrays['qc'][:,0],obs.nCount_RNA).mean()),
              "raw_ngenes_equals_metadata_fraction":float((arrays['qc'][:,1]==obs.nFeature_RNA).mean())}}
    (OUT / "ELIGIBILITY_RESULTS.json").write_text(json.dumps(report,indent=2)+"\n")
    qcframe = pd.DataFrame(arrays["qc"],index=obs.index,columns=["raw_library","raw_genes","mitochondrial_fraction","max_gene_fraction"])
    qcframe.join(obs[["donor_id","AuthorCellType"]]).to_csv(OUT / "cell_qc.csv.gz",compression="gzip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--read-expression",action="store_true")
    args = parser.parse_args()
    obs, genes, folds, keys, codes, manifests = setup()
    if args.read_expression:
        read_expression(obs,genes,keys,codes,manifests)
    analyze(obs,genes,keys,codes,manifests)
