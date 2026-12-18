"""Replay the study from bundled records. This command never downloads or trains."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from statistics import mean
from itertools import groupby

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / "studies"
TRACE = STUDIES / "blood_trace"
INPUT = STUDIES / "rare_cells_execution_2026-11-14"
FEEDBACK = STUDIES / "feedback_completion_2026-12-05/results"
BUILD = ROOT / "build"
ARMS = ("high", "low", "weighted")
sys.path.insert(0, str(TRACE))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify():
    """Do this before importing the project analysis modules."""
    if not __debug__:
        raise SystemExit("Use Python without -O. This study uses assertions for its audit.")
    paths = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if name in paths or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Missing or changed input: " + name)
        paths.add(name)
    if len(paths) < 100:
        raise ValueError("Incomplete study manifest")
    return len(paths)


def paired_estimate(values):
    """Two-sided Student interval across paired units, conditional on the donors."""
    import numpy as np
    from scipy.stats import t
    x = np.asarray(values, dtype=float)
    assert x.ndim == 1 and len(x) > 1 and np.isfinite(x).all()
    m = x.mean()
    r = t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x)**.5
    return [float(k) for k in (m, m-r, m+r)]


def marker_summary():
    """Rebuild Table 2 values from individual folds, then form paired seed differences."""
    import numpy as np
    records = load(INPUT / "primary_resolution_2026-11-15/analysis/RESULTS.json")
    grid = {(r["seed"], r["fold"], r["condition"]): r["geometry"]["A"] for r in records["records"]}
    assert len(grid) == len(records["records"]) == 360
    a = np.array([[mean(grid[s, f, c] for f in range(3)) for c in ARMS]
                  for s in range(10000, 10040)])
    with (TRACE / "generated/geometry_by_seed.csv").open() as f:
        saved = sorted(csv.DictReader(f), key=lambda row: int(row['seed']))
    np.testing.assert_allclose(a, [[float(x["A_"+c]) for c in ARMS] for x in saved], atol=1e-12)
    intervals = [paired_estimate(a[:, j] - a[:, j-1]) for j in (1, 2)]
    for name, row in zip(("H1", "H2"), intervals):
        ref = records["fresh_primary"][name]
        np.testing.assert_allclose(row, [ref[k] for k in ("mean", "lower", "upper")], atol=1e-11)
    return a, intervals


def blood_units():
    """Reaggregate the validation-selected operating points. Four folds cover eight donors."""
    records = []
    for file in sorted((FEEDBACK / "units").glob("Vd2_*.json")):
        unit = load(file)
        assert unit["complete"]
        records.extend(x for x in unit["records"] if x["d"] == 50)
    records += [load(p) for p in sorted((FEEDBACK / "references").glob("Vd2_*.json"))]
    def key(row):
        return (row["condition"], row["representation"], str(row["draw"]))
    results = {}
    for k, rows in groupby(sorted(records, key=key), key=key):
        rows = list(rows)
        assert sorted(int(r["fold"]) for r in rows) == [0, 1, 2, 3]
        cuts = [r["thresholds"]["0.01"] for r in rows]
        assert all(c["validation"]["FP"] * 100 <= c["validation"]["negatives"] for c in cuts)
        counts = {field: sum(c["test"][field] for c in cuts) for field in ("FN", "FP", "positives", "negatives")}
        assert counts["positives"] == 1619 and counts["negatives"] == 71640
        aps = [x for r in rows for x in r["AP_by_group"].values()]
        assert len(aps) == 8
        metrics = dict(AP=mean(aps), FN=counts["FN"], FPR=counts["FP"]/counts["negatives"])
        if all(r.get("marker") for r in rows):
            for name in ("decoder", "ridge"):
                metrics[name] = mean(r["marker"][name+"_marker_mse"] for r in rows)
        results[k] = metrics
    return results


def blood_table():
    raw = blood_units()
    specs = [("All genes", "all_genes", "all_genes", "--", "--"),
             ("PCA", "A", "pca", "140", "0.5%"),
             ("Tied", "A", "relu", "140", "0.5%"),
             ("Tied", "AW", "relu", "140", "5%"),
             ("Tied", "N500W", "relu", "500", "5%"),
             ("Untied", "A", "untied", "140", "0.5%"),
             ("Untied", "AW", "untied", "140", "5%")]
    # N500W was an existing fit. Its decoder errors are in the stage 2 log, outside the threshold rerun.
    log = (STUDIES / "framework_groundtruth_2026-12-04/logs/verdicts_stage2.log").read_text()
    vd = log.split("Vd2+ gamma-delta T cells, relu: means over units", 1)[1].split("MAIT cells,", 1)[0]
    line = next(s for s in vd.splitlines() if re.match(r"\s*N500W\s+d=50\s", s))
    extra = [float(v) for v in line.split("|")[4].split("/")]
    def span(v, fmt):
        lo, hi = min(v), max(v)
        return format(lo, fmt) + ("--" + format(hi, fmt) if lo != hi else "")
    table = []
    for name, condition, rep, n, weight in specs:
        selected = [row for (c,r,_), row in raw.items() if (c,r)==(condition,rep)]
        assert len(selected) == (1 if name=="All genes" else 3), (condition,rep,raw.keys())
        error = ["--","--"]
        if condition == "N500W":
            error = [f"{v:.2f}" for v in extra]
        elif name in {"Tied", "Untied"}:
            error = [f"{mean(row[k] for row in selected):.2f}" for k in ("decoder","ridge")]
        table.append([name, n, weight, format(mean(x["AP"] for x in selected), ".3f"),
                      span([x["FN"] for x in selected], "d"),
                      span([x["FPR"]*100 for x in selected], ".1f")+"%", *error])
    return table


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def replay(out=BUILD):
    import numpy as np
    import validate_report
    from analyze_marker_directions import analyze, plot
    out.mkdir(exist_ok=True, parents=True)
    m = validate_report.validate()
    a, intervals = marker_summary()
    m["marker_changes"] = intervals
    b = blood_table()
    assert b == [[x.replace(r"\%", "%") for x in row] for row in m["blood_table_rows"]], b
    h3 = load(STUDIES / "robustness_extension_2026-11-19/step3_cohort/SUMMARY.json")["primary"]
    np.testing.assert_allclose(h3["by_block"], m["atlas_primary"]["by_block"])
    # The original eight-block summary used a t table rounded to three decimals.
    center = np.mean(h3["by_block"])
    radius = 2.365 * np.std(h3["by_block"], ddof=1) / np.sqrt(8)
    np.testing.assert_allclose([center, center-radius, center+radius], [h3["mean"], *h3["t_interval_95"]])
    m["atlas_full_precision_t"] = paired_estimate(h3["by_block"])
    np.testing.assert_array_equal(np.round(m["atlas_full_precision_t"], 2),
                                  np.round([h3["mean"], *h3["t_interval_95"]], 2))
    f = m["followups"]
    geo = f["cell_type_geometry"]["HCA"]
    prog = m["gene_programs"]["means"]
    rates = m["marrow_logistic_rates"]
    matrix = [
        ("Shared signal length", geo["mean_shared"]),
        ("Distinct signal length", geo["mean_distinct"]),
        ("CD14 neighbors (%)", [r["CD14_neighbors_percent"] for r in rates]),
        ("Program overlap with cDC2",prog["overlap"]),
        ("Linear r squared",prog["linear"]), ("Decoder r squared",prog["decoder"]),
        ("Marker distinctness (5 seeds, reported)",m["distinctness_by_study"]["5 seeds (reported)"]),
        ("Marker distinctness (40 seeds)",a.mean(0)), ("Neuron sharing",f["sharing"]["means"]),
        ("Genes in superposition",f["nonlinear_count_by_condition"]["means"]),
        ("AP against precursors",m["marrow_AP_by_comparison"]["lr_ap_pre"]),
        ("AP across marrow",m["marrow_logistic_AP"]), ("Missed of 2580 (mean)",[r["fn"] for r in rates]),
        ("Test false-positive rate (%)",[r["fpr_percent"] for r in rates])]
    write_csv(out/"table2_marrow.csv",["metric","5% uniform","0.5% uniform","0.5% weighted to 5%"],
              [[name,*values] for name, values in matrix])
    write_csv(out/"table3_blood.csv",["input","targets","loss share","AP","missed of 1619","test FPR","decoder MSE","ridge MSE"],b)
    write_csv(out/"paired_effects.csv",["comparison","unit","mean difference","95% lower","95% upper"],[
        ["H1 change in A","seed",*intervals[0]],["H2 change in A","seed",*intervals[1]],
        ["H3 decoder minus ridge change in MSE","block",*paired_estimate(h3["by_block"])],
        ["Additional missed cDC2 cells","seed",*m["marrow_extra_misses_and_95ci_over_seeds"]]])
    plot(analyze(TRACE),out/"figure1.pdf")
    (out/"validation.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    return m


def compile_paper():
    import validate_report as checks
    for exe in ("pdflatex","bibtex","pdftotext"):
        if not shutil.which(exe):
            raise SystemExit(f"Paper rebuild needs {exe}. See README.md. The numerical replay can run without TeX.")
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        p = Path(tmp)
        for f in checks.SOURCES:
            (p/f).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/"paper"/f,p/f)
        for job in ["pdflatex","bibtex","pdflatex","pdflatex"]:
            cmd = ["bibtex","main"] if job=="bibtex" else ["pdflatex","-halt-on-error","-interaction=nonstopmode","main.tex"]
            result = subprocess.run(cmd,cwd=p,capture_output=True,text=True)
            if result.returncode:
                raise RuntimeError(result.stdout[-1200:] + result.stderr[-500:])
        checked=checks.validate_pdf(p)
        pdf = BUILD/"final_Nguyen_Katebe.pdf"
        shutil.copyfile(p/"main.pdf",pdf)
        def words(src):
            return subprocess.check_output(["pdftotext",str(src),"-"]).split()
        checked["matches_archived_text"] = words(pdf)==words(ROOT/"paper"/pdf.name)
        (BUILD/"paper_check.json").write_text(json.dumps(checked,indent=2)+"\n")
        if not checked["matches_archived_text"]:
            raise ValueError("Rebuilt PDF text differs. Compare TeX versions and build/ against paper/.")
        print("Paper matches the supplied PDF text. Five main pages and one reference page.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--check",action="store_true",help="Check files without third-party packages")
    modes.add_argument("--paper",action="store_true",help="Also compile and verify the LaTeX report")
    args=parser.parse_args()
    print(f"Verified {verify()} input files.")
    if not args.check:
        m=replay()
        print("Marrow AP across all cell types:", [round(x,3) for x in m["marrow_logistic_AP"]])
        print("Atlas blocks favoring ridge:",sum(x>0 for x in m["atlas_primary"]["by_block"]),"/ 8")
        print("Rebuilt Tables 2 and 3, paired estimates and Figure 1 in build/.")
        if args.paper:
            compile_paper()
