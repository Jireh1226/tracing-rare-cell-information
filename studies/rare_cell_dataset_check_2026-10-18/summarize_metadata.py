"""Count-only study/assay/target audit. No outcome-driven target selection."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
TARGETS = ["hematopoietic stem cell", "hematopoietic multipotent progenitor cell", "common myeloid progenitor"]

obs = pd.read_csv(ROOT / "observations.csv.gz", index_col=0, low_memory=False)
print("Shape", obs.shape)
for c in ["Study", "Sorting", "assay", "AuthorCellType", "AuthorCellType_Broad", "is_primary_data"]:
    print(c, obs[c].value_counts().to_dict())
groups = ["Study", "Sorting", "assay"]
summary = obs.groupby(groups, dropna=False).agg(cells=("donor_id", "size"), donor_labels=("donor_id", "nunique"), cell_types=("cell_type", "nunique"))
summary.to_csv(ROOT / "study_sorting_assay_summary.csv")
print(summary.to_string())
obs.groupby(["Study", "Sorting", "assay", "donor_id", "cell_type", "AuthorCellType"], dropna=False).size().rename("n").reset_index().to_csv(ROOT / "study_donor_type_counts.csv", index=False)
donors = obs.groupby(["Study", "donor_id", "Sorting", "assay"], dropna=False).size().rename("n").reset_index()
donors.to_csv(ROOT / "source_donor_sample_counts.csv", index=False)
print(donors.to_string(index=False))
reports = []
for keys, g in obs.groupby(groups, dropna=False):
    counts = pd.crosstab(g.donor_id, g.cell_type)
    report = dict(zip(groups, keys))
    report.update(cells=len(g), donor_labels=len(counts), targets={})
    for target in TARGETS:
        v = counts[target] if target in counts else pd.Series(0, index=counts.index)
        report["targets"][target] = {"n": int(v.sum()), "donor_labels_with_any": int((v>0).sum()), "with_20": int((v>=20).sum()), "with_50": int((v>=50).sum()), "with_100": int((v>=100).sum()), "per_donor_label": {str(k):int(n) for k,n in v.items()}}
    reports.append(report)
(ROOT / "TARGET_SUPPORT.json").write_text(json.dumps(reports, indent=2))
print(json.dumps(reports, indent=2))
