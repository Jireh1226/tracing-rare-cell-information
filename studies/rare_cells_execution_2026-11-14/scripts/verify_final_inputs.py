"""Recheck input/source integrity without replacing the original audit."""
import json
import os
import stat
from pathlib import Path

import audit_preparation
from build_raw_cache import ROOT, save_json, sha256


def main():
    assert Path.cwd().resolve() == ROOT and ROOT.stat().st_uid == os.getuid()
    assert stat.S_IMODE(ROOT.stat().st_mode) == 0o700
    destination = ROOT/"results/final_input_integrity_v1.json"
    assert not destination.exists()
    raw_path = ROOT/"manifests/raw_cache.json"
    raw = json.loads(raw_path.read_text())
    raw_hashes = {}
    for key, name in (("counts_sha256", "hca_counts.npz"),
                      ("obs_sha256", "hca_observations.csv.gz"),
                      ("genes_sha256", "gene_metadata.csv.gz")):
        actual = sha256(ROOT/"data/raw"/name)
        assert actual == raw[key], name
        raw_hashes[name] = actual
    lock_path = ROOT/"manifests/gpu1_recovery_source_lock.json"
    locked = json.loads(lock_path.read_text())
    for relative, expected in locked.items():
        assert sha256(ROOT/relative) == expected, relative
    before = sha256(ROOT/"manifests/preparation_audit.json")
    reports = []
    original_writer = audit_preparation.save_json
    try:
        # Reuse every original audit check; redirect its single report in memory.
        audit_preparation.save_json = lambda path, record: reports.append(record)
        audit_preparation.main()
    finally:
        audit_preparation.save_json = original_writer
    assert len(reports) == 1 and reports[0]["status"] == "passed"
    assert sha256(ROOT/"manifests/preparation_audit.json") == before
    save_json(destination, {"status": "passed", "owner_uid": os.getuid(),
        "project_mode": "0700", "root": str(ROOT), "raw_hashes": raw_hashes,
        "raw_manifest_sha256": sha256(raw_path), "locked_source_count": len(locked),
        "source_lock_sha256": sha256(lock_path), "preparation_recheck": reports[0],
        "original_preparation_audit_unchanged_sha256": before,
        "environment_lock_sha256": sha256(ROOT/"configs/environment.lock.txt"),
        "script_sha256": sha256(Path(__file__)),
        "scope": "Current account-scoped input/source integrity and original split checks; no refitting"})
    print(json.dumps({"final_input_integrity": "passed", "locked_sources": len(locked),
                      "original_audit_preserved": True}))


if __name__ == "__main__":
    main()
