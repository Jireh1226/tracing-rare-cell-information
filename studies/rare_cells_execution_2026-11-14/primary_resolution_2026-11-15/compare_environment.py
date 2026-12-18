"""Read-only package comparison; writes only a new audit receipt."""
import hashlib
import json
import platform
import site
import sys
from datetime import datetime, timezone
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

ROOT = Path('/work/rare-cell-study')
OUT = ROOT/'primary_resolution_2026-11-15'
source = ROOT/'manifests/environment_check.json'
assert Path.cwd().resolve()==ROOT and Path(sys.prefix)==ROOT/'.venv'
original_bytes = source.read_bytes()
original = json.loads(original_bytes)
current = {name:version(name) for name in original['packages']}
imports = {}
for name in ['numpy','scipy','pandas','sklearn','torch','matplotlib']:
    location = Path(import_module(name).__file__).resolve()
    assert location.is_relative_to(ROOT/'.venv')
    imports[name] = str(location)
assert current==original['packages']
assert platform.python_version()==original['python']
assert not site.ENABLE_USER_SITE
assert source.read_bytes()==original_bytes
report = dict(status='PASS',utc=datetime.now(timezone.utc).isoformat(),
    original_utc=original['utc'],python=platform.python_version(),packages=current,
    import_locations=imports,user_site_enabled=site.ENABLE_USER_SITE,
    original_manifest_sha256=hashlib.sha256(original_bytes).hexdigest(),
    auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    original_manifest_unchanged=True,packages_installed_or_modified=False,
    fresh_weights_predictions_or_outcomes_read=False,
    limitation='Version and import-path comparison, not a binary-level operating-system fingerprint')
destination = OUT/'ENVIRONMENT_COMPARISON.json'
with destination.open('x') as stream:
    json.dump(report,stream,indent=2)
    stream.write('\n')
print(json.dumps(report,indent=2))
