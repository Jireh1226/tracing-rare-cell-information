"""Independent metadata-count feasibility audit. Does not load expression or fit.

Run with Python 3; emits a machine-readable audit JSON alongside this script.
Candidate target HSC is NOT the current Tabula Sapiens precursor target.
"""
import csv
import gzip
import hashlib
import json
import random
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CURRENT = Path("/home/researcher/Desktop/GPT-professor/Advanced Macheine/project/rare_cells_2026-10-17")
HSC = "hematopoietic stem cell"
MPP = "hematopoietic multipotent progenitor cell"


def exact_max(positive, negative, fraction):
    """Largest pool supporting an exact rational fraction, no replacement."""
    numerator, denominator = fraction.numerator, fraction.denominator
    return denominator * min(positive // numerator, negative // (denominator - numerator))


def summarize(counts, target, folds, close_negative=None):
    all_donors = set(counts)
    results = []
    for index, fold in enumerate(folds):
        train = sorted(all_donors - set(fold["test"]) - set(fold["validation"]))
        assert not set(fold["test"]).intersection(fold["validation"])
        row = {"fold": index, "train": train, **fold}
        for part in ("train", "validation", "test"):
            cells = sum(sum(counts[d].values()) for d in row[part])
            positives = sum(counts[d].get(target, 0) for d in row[part])
            row[part + "_counts"] = {"cells": cells, "target": positives, "non_target": cells - positives}
            if close_negative:
                row[part + "_counts"]["MPP_close_negative"] = sum(counts[d].get(close_negative, 0) for d in row[part])
        if close_negative:
            row["train_MPP_ge_400"] = row["train_counts"]["MPP_close_negative"] >= 400
        p = row["train_counts"]["target"] - 100
        n = row["train_counts"]["non_target"] - 400
        assert p >= 0 and n >= 0
        row["after_100_target_400_nontarget_probe"] = {"target": p, "non_target": n}
        row["max_exact_AE_n"] = {str(f): exact_max(p, n, f) for f in (Fraction(1, 200), Fraction(1, 20))}
        row["supports_2400"] = all(row["max_exact_AE_n"][str(f)] >= 2400 for f in (Fraction(1, 200), Fraction(1, 20)))
        results.append(row)
    per_fraction = {str(f): min(row["max_exact_AE_n"][str(f)] for row in results) for f in (Fraction(1, 200), Fraction(1, 20))}
    return {"target": target, "folds": results, "max_common_AE_n_by_fraction": per_fraction, "max_common_AE_n_both_fractions": min(per_fraction.values()) // 200 * 200}


counts = {}
with (ROOT / "study_donor_type_counts.csv").open() as stream:
    for row in csv.DictReader(stream):
        if row["Study"] == "HCA_BM" and row["Sorting"] == "Bulk" and row["assay"] == "10x 3' v2":
            donor = counts.setdefault(row["donor_id"], {})
            donor[row["cell_type"]] = donor.get(row["cell_type"], 0) + int(row["n"])

# Reproducible count-only construction, not optimized against fitted outcomes:
# 1. Descending HSC count (ID breaks ties), assign to smallest HSC-total test
#    fold (fold index breaks ties). Each donor is tested exactly once.
# 2. In fold order, validation is the highest-HSC donor outside that test fold
#    who has not already been a validation donor. Other donors supply AE/probe.
ordered = sorted(counts, key=lambda donor: (-counts[donor][HSC], donor))
test_groups = [[], [], []]
for donor in ordered:
    index = min(range(3), key=lambda i: (sum(counts[d][HSC] for d in test_groups[i]), i))
    test_groups[index].append(donor)
used_validation = set()
folds = []
for group in test_groups:
    validation = next(d for d in ordered if d not in group and d not in used_validation)
    used_validation.add(validation)
    folds.append({"test": sorted(group), "validation": [validation]})

current_counts = {}
with (CURRENT / "data_audit/10x3v3_cell_type_by_donor.csv").open() as stream:
    for row in csv.DictReader(stream):
        for donor, value in row.items():
            if donor != "cell_type":
                current_counts.setdefault(donor, {})[row["cell_type"]] = int(value)
current_folds = [
    {"test": ["TSP2", "TSP27"], "validation": ["TSP25"]},
    {"test": ["TSP21", "TSP25"], "validation": ["TSP14"]},
    {"test": ["TSP14"], "validation": ["TSP27"]},
]
report = {
    "scope": "Count-only; new candidate target, no expression read, no fitting, no proposal edits",
    "plan_status": "Exploratory count-designed split illustration, not an adopted analysis plan",
    "interpretation": "5000 is count-feasible, not powered, quality-controlled, validated, or optimal; only 6 spare HSC remain in the tightest training fold at 5%",
    "split_rule": "Sort donors by descending HSC count then donor ID; greedily assign each to the lowest-HSC-total test fold, breaking ties by fold index. In fold order choose the highest-HSC remaining donor outside that test fold who has not already served as validation. All other donors are training donors.",
    "HCA_BM": summarize(counts, HSC, folds, MPP),
    "current_Tabula_Sapiens": summarize(current_counts, "hematopoietic precursor cell", current_folds),
}

# Independently re-read cell-level metadata and reproduce paired sampling.
# No expression arrays, outcomes, model fitting, or predictive evaluations.
cells = {}
with gzip.open(ROOT / "observations.csv.gz", "rt") as stream:
    for row in csv.DictReader(stream):
        if row["Study"] == "HCA_BM" and row["Sorting"] == "Bulk" and row["assay"] == "10x 3' v2":
            assert row["Cell"] not in cells
            cells[row["Cell"]] = (row["donor_id"], row["cell_type"])
observed_counts = {}
for donor, label in cells.values():
    donor_counts = observed_counts.setdefault(donor, {})
    donor_counts[label] = donor_counts.get(label, 0) + 1
assert observed_counts == counts


def digest(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


sampling = {
    "python_version": sys.version,
    "rng": "stdlib random.Random(seed + 1000 * fold); lexicographically sorted initial cell IDs; shuffle positives then negatives",
    "seeds": [17, 29, 43, 53, 71],
    "AE_n": 5000,
    "probe_target": 100,
    "probe_other": 400,
    "frequency_target_counts": {"0.005": 25, "0.05": 250},
    "background_pairing": "High-frequency 4750-background set is a subset of low-frequency 4975-background set; exact identical background sets are impossible at fixed total size and differing target counts",
    "metadata_tables_match_observations": True,
    "checks": [],
}
for fold_id, fold in enumerate(report["HCA_BM"]["folds"]):
    donor_sets = {part: set(fold[part]) for part in ("train", "validation", "test")}
    assert not donor_sets["train"] & donor_sets["validation"]
    assert not donor_sets["train"] & donor_sets["test"]
    assert not donor_sets["validation"] & donor_sets["test"]
    assert set.union(*donor_sets.values()) == set(counts)
    target_ids = sorted(cell for cell, (donor, label) in cells.items() if donor in donor_sets["train"] and label == HSC)
    other_ids = sorted(cell for cell, (donor, label) in cells.items() if donor in donor_sets["train"] and label != HSC)
    validation_ids = {cell for cell, (donor, label) in cells.items() if donor in donor_sets["validation"]}
    test_ids = {cell for cell, (donor, label) in cells.items() if donor in donor_sets["test"]}
    for seed in sampling["seeds"]:
        rng = random.Random(seed + 1000 * fold_id)
        positive, negative = target_ids.copy(), other_ids.copy()
        rng.shuffle(positive)
        rng.shuffle(negative)
        probe = set(positive[:100]) | set(negative[:400])
        assert len(probe) == 500
        assert sum(cells[cell][1] == HSC for cell in probe) == 100
        assert not probe & (validation_ids | test_ids)
        draws = {}
        for fraction, n_target in sampling["frequency_target_counts"].items():
            pos = set(positive[100:100 + n_target])
            neg = set(negative[400:400 + 5000 - n_target])
            representation = pos | neg
            assert len(representation) == 5000
            assert len(pos) == n_target
            assert len(neg) == 5000 - n_target
            assert sum(cells[cell][1] == HSC for cell in representation) == n_target
            assert not representation & probe
            assert not representation & (validation_ids | test_ids)
            draws[fraction] = (pos, neg, representation)
        assert draws["0.005"][0] < draws["0.05"][0]
        assert draws["0.05"][1] < draws["0.005"][1]
        sampling["checks"].append({
            "fold": fold_id,
            "seed": seed,
            "all_assertions_passed": True,
            "donor_sets_disjoint": True,
            "probe_n_unique": len(probe),
            "probe_target_n": 100,
            "probe_other_n": 400,
            "probe_fixed_across_frequencies_sha256": digest(probe),
            "AE_disjoint_from_probe_validation_test": True,
            "targets_nested": True,
            "backgrounds_nested": True,
            "draws": {fraction: {"n_unique": len(draw[2]), "n_target": len(draw[0]), "n_other": len(draw[1]), "cell_ids_sha256": digest(draw[2])} for fraction, draw in draws.items()},
        })
sampling["all_30_sampling_conditions_passed"] = len(sampling["checks"]) == 15
report["HCA_BM"]["sampling_validation"] = sampling
output = ROOT / "INDEPENDENT_COUNT_SPLIT_RESULTS.json"
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"output": str(output), "all_30_sampling_conditions_passed": sampling["all_30_sampling_conditions_passed"], "HCA_max_common_AE_n": report["HCA_BM"]["max_common_AE_n_both_fractions"], "current_max_common_AE_n": report["current_Tabula_Sapiens"]["max_common_AE_n_both_fractions"]}, indent=2))
