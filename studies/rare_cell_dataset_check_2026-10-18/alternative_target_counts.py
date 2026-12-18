"""Metadata-only support check using the existing illustrative HCA donor folds.

Counts are not a power calculation, marker validation, or adopted protocol.
No expression arrays, training, new split optimization, or proposal edits.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
metadata = pd.read_csv(
    ROOT / "observations.csv.gz",
    usecols=["Study", "Sorting", "assay", "donor_id", "AuthorCellType"],
)
hca = metadata[
    (metadata.Study == "HCA_BM")
    & (metadata.Sorting == "Bulk")
    & (metadata.assay == "10x 3' v2")
]
counts = pd.crosstab(hca.donor_id, hca.AuthorCellType)
folds = json.loads((ROOT / "INDEPENDENT_COUNT_SPLIT_RESULTS.json").read_text())[
    "HCA_BM"
]["folds"]
report = {
    "scope": "Metadata support only; pre-QC, no marker or precision assessment",
    "source_cells": len(hca),
    "source_donors": len(counts),
    "label_field": "AuthorCellType",
    "splits": "Existing HSC-count-designed illustrative folds, not retuned per target",
    "probe_reserve": {"target": 100, "other": 400},
    "maximum_definition": "Largest common N divisible by 200 allowing exact 0.5% and 5% draws without replacement, after probe reserves",
    "targets": {},
}
for target in ["HSC", "pDC", "cDC2", "Early GMP", "Plasma Cell", "CD16 Mono"]:
    rows = []
    for fold in folds:
        train = counts.loc[fold["train"]]
        positive = int(train[target].sum()) - 100
        negative = int(train.to_numpy().sum()) - int(train[target].sum()) - 400
        # At N=200*m, high-frequency positives=10*m, low-frequency negatives=199*m.
        maximum = 200 * min(positive // 10, negative // 199)
        rows.append({
            "fold": fold["fold"],
            "train": fold["train"],
            "validation": fold["validation"],
            "test": fold["test"],
            "train_target_after_probe": positive,
            "train_other_after_probe": negative,
            "validation_target": int(counts.loc[fold["validation"], target].sum()),
            "test_target": int(counts.loc[fold["test"], target].sum()),
            "maximum_AE_N": maximum,
            "supports_10000": maximum >= 10000,
            "supports_15000": maximum >= 15000,
        })
    report["targets"][target] = {
        "total": int(counts[target].sum()),
        "minimum_per_donor": int(counts[target].min()),
        "per_donor": {str(k): int(v) for k, v in counts[target].items()},
        "source_prevalence": float(counts[target].sum() / len(hca)),
        "maximum_common_AE_N": min(row["maximum_AE_N"] for row in rows),
        "folds": rows,
    }
output = ROOT / "ALTERNATIVE_TARGET_COUNTS.json"
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({
    "output": str(output),
    "targets": {key: {
        "total": value["total"],
        "minimum_per_donor": value["minimum_per_donor"],
        "maximum_common_AE_N": value["maximum_common_AE_N"],
    } for key, value in report["targets"].items()},
}, indent=2))
