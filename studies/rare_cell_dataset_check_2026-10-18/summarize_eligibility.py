"""Summarize completed eligibility checks; no model fitting or remote reads."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from assess_target_eligibility import allocate

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "eligibility"
results = json.loads((OUT / "ELIGIBILITY_RESULTS.json").read_text())
provenance = json.loads((OUT / "expression_provenance.json").read_text())
obs = pd.read_csv(ROOT / "observations.csv.gz", index_col=0, low_memory=False).iloc[:96791]
qc = pd.read_csv(OUT / "cell_qc.csv.gz", index_col=0)
assert obs.index.equals(qc.index)
checks = [c for fold in results["folds"] for sample in fold["sampling"] for c in sample["checks"]]
assert len(checks) == 90
assert all(c["target_nested"] and c["background_nested"] and c["target_donor_coverage"] for c in checks)
summary = {"scope": "Data eligibility, not hypothesis results or an adopted sampling protocol",
           "source_cells": len(obs), "genes": results["genes"], "donors": obs.donor_id.nunique(),
           "raw_count_read_bytes": provenance["bytes_fetched"], "paired_draws_passed": len(checks),
           "allocations_passed": len(checks)*2, "candidates": {}, "qc": {},
           "recomputed_vs_imported_qc": {}, "balanced_probe_capacity": [],
           "source_sha256": hashlib.sha256((ROOT / "assess_target_eligibility.py").read_bytes()).hexdigest(),
           "plan_sha256": hashlib.sha256((ROOT / "ELIGIBILITY_PLAN.txt").read_bytes()).hexdigest()}
for target in ["cDC2", "Early GMP"]:
    folds = [f for f in results["folds"] if f["target"] == target]
    marker_sets = [{g["symbol"] for g in f["panels"]["target"]["genes"]} for f in folds]
    summary["candidates"][target] = {
        "total_target_cells": int((obs.AuthorCellType == target).sum()),
        "references": [f["reference"] for f in folds],
        "all_existing_marker_gates_pass": all(f["panels"][side]["passes_existing_minimum_two"] for f in folds for side in ["target", "reference"]),
        "shared_top20_markers": sorted(set.intersection(*marker_sets)),
        "current_reference_probe_counts": [f["probe_reference"] for f in folds],
        "target_test_counts": [sum(f["by_donor"][d][target]["n"] for d in f["test"]) for f in folds],
        "reference_test_counts": [sum(f["by_donor"][d][f["reference"]]["n"] for d in f["test"]) for f in folds],
    }
    for fold in folds:
        # Count-only feasibility of the prospective 100 target / 100 reference /
        # 300 other reserve. Preserve at least 20 reference rows per training donor.
        capacity = {d: max(0, fold["by_donor"][d][fold["reference"]]["n"] - 20) for d in fold["train"]}
        quota = allocate(100, capacity)
        summary["balanced_probe_capacity"].append({
            "target":target,"fold":fold["fold"],"reference":fold["reference"],
            "reference_reserve_quota":quota,
            "remaining_reference_per_donor":{d:fold["by_donor"][d][fold["reference"]]["n"]-quota[d] for d in quota},
            "count_feasible":True,
            "status":"Count check only; changing the reserve requires a documented selection rule and rerunning training-only marker/reference selection"})
for label in ["cDC2", "Pre-cDC", "Early GMP", "BFU-E", "LMPP"]:
    ix = obs.AuthorCellType == label
    source = obs.loc[ix]
    summary["qc"][label] = {
        "n":int(ix.sum()),"median_raw_library":float(qc.loc[ix,"raw_library"].median()),
        "median_raw_detected_genes":float(qc.loc[ix,"raw_genes"].median()),
        "median_mitochondrial_fraction":float(qc.loc[ix,"mitochondrial_fraction"].median()),
        "annotated_phase_proportions":source.CyclePhase.value_counts(normalize=True).to_dict(),
        "median_source_scrublet_score":float(source.scrublet_scores.median()),
    }
for raw, imported in [("raw_library", "nCount_RNA"),("raw_genes", "nFeature_RNA")]:
    ratio = qc[raw].to_numpy() / obs[imported].to_numpy()
    summary["recomputed_vs_imported_qc"][raw] = {
        "matching_fraction":float(np.isclose(qc[raw],obs[imported]).mean()),
        "ratio_quantiles":{str(p):float(np.quantile(ratio,p)) for p in [0,.1,.5,.9,1]},
        "action":"Use matrix-derived library sizes, detection counts and mitochondrial fractions; provenance of the imported QC fields is not reconciled by this assessment"}
(OUT / "ELIGIBILITY_SUMMARY.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
