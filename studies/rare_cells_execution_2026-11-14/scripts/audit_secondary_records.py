"""Read-only checks of the complete secondary grid's saved artifacts.

Checks budgets, checkpoint/selection rules, arrays and validation scores.
Does not refit, change selections or inspect test-label performance.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from build_raw_cache import ROOT, save_json, sha256


def main():
    assert Path.cwd().resolve() == ROOT
    destination = ROOT/"results/secondary_record_audit_v1.json"
    assert not destination.exists()
    source = ROOT/"results/secondary_selection_v1/SUMMARY.json"
    summary = json.loads(source.read_text())
    assert summary["status"] == "complete" and len(summary["records"]) == 60
    expected = {(f, s, r, c) for f in range(3) for s in range(5)
                for r in ("primary", "sensitivity") for c in ("high", "low")}
    assert {(r["fold"], r["seed"], r["width_role"], r["condition"])
            for r in summary["records"]} == expected
    for name, digest in summary["lock"].items():
        path = ROOT/("results/main_fits_v1/SUMMARY.json" if name == "main_fits_sha256" else name)
        assert sha256(path) == digest, name
    main = json.loads((ROOT/"results/main_fits_v1/SUMMARY.json").read_text())
    lookup = {r["run"]: r for r in main["fits"]}
    obs = pd.read_csv(ROOT/"data/raw/hca_observations.csv.gz", index_col=0, low_memory=False)
    labels = (obs.AuthorCellType == "cDC2").to_numpy()
    related = obs.AuthorCellType.isin(["cDC2", "Pre-cDC"]).to_numpy()
    parts = {f: np.load(ROOT/f"data/processed/fold_{f}/partitions.npz") for f in range(3)}
    candidates_checked = configurations_checked = retries = failed = 0
    validation_differences, learned_dead_features, hashes = [], [], {}
    for record in summary["records"]:
        folder = ROOT/record["folder"]
        assert sha256(folder/"selection.json") == record["selection_sha256"]
        original = lookup[record["source_run"]]
        assert sha256(ROOT/record["source_run"]/"selected.npz") == original["selected_sha256"]
        selection = json.loads((folder/"selection.json").read_text())
        assert set(selection["arms"]) == {"sparse", "dense", "random_sparse", "random_dense"}
        validation = parts[record["fold"]]["validation"]
        validation = validation[related[validation]]
        for arm, arm_record in selection["arms"].items():
            sparse = "sparse" in arm
            learned = not arm.startswith("random_")
            active_values = [record["width"]//v for v in (8, 4, 2)] if sparse else [None]
            assert [c["active"] for c in arm_record["candidates"]] == active_values
            assert arm_record["validation_configurations"] == 9
            chosen = max(arm_record["candidates"], key=lambda c: c["best_validation_AP"])
            assert arm_record["chosen"] == chosen
            for candidate in arm_record["candidates"]:
                fit_folder = folder/candidate["fit_folder"]
                fit = json.loads((fit_folder/"fit.json").read_text())
                assert (fit["learned"], fit["seed"], fit["expanded"], fit["active"]) == (
                    learned, record["seed"], 256, candidate["active"])
                history = fit["history"]
                if learned:
                    assert [h["epoch"] for h in history] == list(range(101))
                    losses = np.asarray([h["validation_mse"] for h in history])
                    assert np.isfinite(losses).all()
                    assert fit["selected_epoch"] == int(np.argmin(losses))
                    assert fit["selected_validation_mse"] == losses[fit["selected_epoch"]]
                    assert all(np.isfinite(h["training_mse"]) and
                               0 <= h["training_dead_features"] <= 256 for h in history)
                    learned_dead_features.append(fit["selected_training_dead_features"])
                else:
                    assert history == [] and fit["selected_epoch"] == 0
                weights = np.load(fit_folder/"selected.npz")
                assert set(weights.files) == {"encoder", "decoder", "encoder_bias", "decoder_bias"}
                assert weights["encoder"].shape == weights["decoder"].shape == (256, record["width"])
                assert all(np.isfinite(weights[k]).all() for k in weights.files)
                if not learned:
                    np.testing.assert_array_equal(weights["encoder"], weights["decoder"])
                    assert not weights["encoder_bias"].any() and not weights["decoder_bias"].any()
                classifier = folder/candidate["classifier_folder"]
                readout = json.loads((classifier/"selection.json").read_text())
                assert readout["selection_scope"] == "training and validation labels only"
                values = [.01, 1., 100.] if sparse else np.logspace(-4, 4, 9)
                configs = readout["configurations"]
                np.testing.assert_array_equal([c["C"] for c in configs], values)
                valid = [c for c in configs if c["status"] == "converged"]
                winner = max(valid, key=lambda c: c["validation_related_ap"])
                assert readout["selected"] == winner
                assert (candidate["C"], candidate["best_validation_AP"]) == (
                    winner["C"], winner["validation_related_ap"])
                for config in configs:
                    assert [a["max_iter"] for a in config["attempts"]] in ([5000], [5000, 20000])
                    retries += len(config["attempts"]) == 2
                    failed += config["status"] == "failed"
                scores = np.load(classifier/"scores.npz")["scores"]
                assert scores.shape == (len(obs),) and np.isfinite(scores).all()
                delta = float(average_precision_score(labels[validation], scores[validation]) - winner["validation_related_ap"])
                validation_differences.append({"candidate": str(classifier.relative_to(ROOT)), "delta": delta})
                hashes[str((fit_folder/"selected.npz").relative_to(ROOT))] = sha256(fit_folder/"selected.npz")
                hashes[str((classifier/"selected.npz").relative_to(ROOT))] = sha256(classifier/"selected.npz")
                candidates_checked += 1
                configurations_checked += len(configs)
            score_path = folder/arm_record["score_file"]
            assert sha256(score_path) == arm_record["scores_sha256"]
            np.testing.assert_array_equal(np.load(score_path)["scores"],
                np.load(folder/chosen["classifier_folder"]/"scores.npz")["scores"])
    assert candidates_checked == 480 and configurations_checked == 2160
    flags = [r for r in validation_differences if abs(r["delta"]) > 1e-5]
    save_json(destination, {"status": "passed_with_flags" if flags else "passed",
        "bundles_checked": 60, "candidates_checked": candidates_checked,
        "classifier_configurations_checked": configurations_checked,
        "retried_configurations": retries, "failed_configurations": failed,
        "validation_AP_discrepancy_flags": flags,
        "max_validation_AP_rounding_difference": max(abs(r["delta"]) for r in validation_differences),
        "learned_selected_dead_features": {"count": len(learned_dead_features),
            "min": min(learned_dead_features), "max": max(learned_dead_features)},
        "weight_hashes": hashes, "source_sha256": sha256(source),
        "script_sha256": sha256(Path(__file__)),
        "scope": "Saved-artifact and validation checks only; no refitting or held-out-label scoring"})
    print(json.dumps({"secondary_record_audit": "passed_with_flags" if flags else "passed",
                      "bundles": 60, "candidates": candidates_checked,
                      "configurations": configurations_checked, "flags": len(flags)}))


if __name__ == "__main__":
    main()
