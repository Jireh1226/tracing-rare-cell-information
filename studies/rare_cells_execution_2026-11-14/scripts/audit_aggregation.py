"""Verify donor/seed aggregation from saved outcomes, without refitting.

This independently checks the retention ratios, paired contrasts, intervals and
joint reading rule used in the primary report. It makes no new selection.
"""
import csv
import json
import math
import statistics
from pathlib import Path

from scipy.stats import t

from build_raw_cache import ROOT, save_json, sha256


def ci(values):
    assert len(values) == 5 and all(math.isfinite(x) for x in values)
    center = statistics.mean(values)
    half = float(t.ppf(.975, 4)) * statistics.stdev(values) / math.sqrt(5)
    return {"mean": center, "low": center-half, "high": center+half,
            "seeds": list(values)}


def direction(interval, positive=True):
    lo, hi = interval["low"], interval["high"]
    if positive:
        return "supported" if lo > 0 else "contradicted" if hi < 0 else "unresolved"
    return "supported" if hi < 0 else "contradicted" if lo > 0 else "unresolved"


def same(actual, expected):
    assert math.isclose(float(actual), float(expected), rel_tol=1e-11, abs_tol=1e-12), (actual, expected)


def same_ci(actual, expected):
    for key in ("mean", "low", "high"):
        same(actual[key], expected[key])
    assert len(actual["seeds"]) == len(expected["seeds"]) == 5
    for a, b in zip(actual["seeds"], expected["seeds"]):
        same(a, b)


def aggregate(records):
    assert len(records) == 3 and len({r["fold"] for r in records}) == 3
    donors = [(name, value) for r in records for name, value in r["donors"].items()]
    assert len(donors) == len({name for name, _ in donors}) == 8
    ratios, aps, nulls, linears = [], [], [], []
    for _, value in donors:
        errors = value["errors"]["target"]
        ratio = 1 - errors["marker_mse"] / errors["mean_predictor_mse"]
        same(errors["retention_score"], ratio)
        q = value["identification"]["mlp"]
        same(q["AP_minus_shuffle"], q["AP"]-q["shuffle_mean_AP"])
        ratios.append(ratio)
        aps.append(q["AP"])
        nulls.append(q["shuffle_mean_AP"])
        linears.append(value["identification"]["linear"]["AP"])
    return {"A": statistics.mean(r["geometry"]["A"] for r in records),
            "retention_score": statistics.mean(ratios),
            "MLP_AP": statistics.mean(aps), "shuffle_AP": statistics.mean(nulls),
            "AP_minus_shuffle": statistics.mean(a-n for a, n in zip(aps, nulls)),
            "linear_AP": statistics.mean(linears)}


def main():
    assert Path.cwd().resolve() == ROOT
    out = ROOT/"results/aggregation_audit_v1.json"
    assert not out.exists()
    folder = ROOT/"results/analysis_v1"
    source = json.loads((folder/"RESULTS.json").read_text())
    summary = json.loads((folder/"SUMMARY.json").read_text())
    assert source["status"] == "complete" and len(source["records"]) == 135
    with (folder/"seed_summaries.csv").open() as handle:
        saved_rows = list(csv.DictReader(handle))
    assert len(saved_rows) == 45
    checked = {}
    for row in saved_rows:
        key = (row["model"], row["width_role"], int(row["seed"]), row["condition"])
        assert key not in checked
        records = [r for r in source["records"] if
                   (r["model"], r["width_role"], r["seed"], r["condition"]) == key]
        expected = aggregate(records)
        for name, value in expected.items():
            same(row[name], value)
        checked[key] = expected
    intervals = 0
    for role in ("primary", "sensitivity"):
        s = summary["hypotheses"][role]
        groups = {c: [checked[("relu", role, seed, c)] for seed in range(5)]
                  for c in ("high", "low", "weighted")}
        ca = ci([lo["A"]-hi["A"] for lo, hi in zip(groups["low"], groups["high"])])
        cw = ci([w["A"]-lo["A"] for w, lo in zip(groups["weighted"], groups["low"])])
        same_ci(s["C_A"], ca)
        same_ci(s["C_w"], cw)
        intervals += 2
        checks = [direction(ca, False)]
        for condition in ("high", "low"):
            for metric, margin, label in (("retention_score", .05, "expression_above_5pct"),
                                          ("AP_minus_shuffle", .02, "AP_gain_above_002")):
                values = [r[metric] for r in groups[condition]]
                estimate = ci(values)
                same_ci(s["retention"][condition][metric], estimate)
                intervals += 1
                checks.append(direction(estimate))
                assert s["practical_size_sensitivity"][condition][label] == direction(ci([v-margin for v in values]))
        joint = "supported" if all(c == "supported" for c in checks) else "contradicted" if "contradicted" in checks else "unresolved"
        assert s["H1_statistical_joint_verdict"] == joint
        assert s["H2_directional_verdict"] == direction(cw)
    save_json(out, {"status": "passed", "seed_rows_checked": len(checked),
        "reported_intervals_checked": intervals, "joint_and_directional_verdicts_checked": 4,
        "scope": "Independent aggregation from saved per-donor outcomes; no refitting or changed rules",
        "source_hashes": {name: sha256(folder/name) for name in ("RESULTS.json", "SUMMARY.json", "seed_summaries.csv")},
        "script_sha256": sha256(Path(__file__))})
    print(json.dumps({"aggregation_audit": "passed", "seed_rows": 45, "intervals": intervals}))


if __name__ == "__main__":
    main()
