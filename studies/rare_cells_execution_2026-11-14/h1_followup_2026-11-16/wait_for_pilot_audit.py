"""Run the already-reviewed independent audit after complete pilot receipts."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/work/rare-cell-study')
OUT = ROOT / 'h1_followup_2026-11-16'


def save(name, obj):
    with (OUT / name).open('x') as stream:
        json.dump(obj, stream, indent=2)


def verify():
    assert Path.cwd().resolve() == ROOT and ROOT.stat().st_uid == os.getuid()
    expected = json.loads((OUT / 'AUDITOR_READINESS.json').read_text())
    for name, digest in [('audit_pilot.py', expected['sha256']),
                         ('PILOT_LOCK.json', expected['pilot_lock_sha256'])]:
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest() == digest


def wait():
    verify()
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        if (OUT/'PILOT_DONE.json').exists() and (OUT/'PILOT_FITS_DONE.json').exists():
            verify()
            assert not (OUT/'PILOT_INDEPENDENT_AUDIT.json').exists()
            with (OUT/'independent_audit.log').open('x') as log:
                result = subprocess.run(['bash', str(ROOT/'scripts/run_jarvis_python.sh'),
                    str(OUT/'audit_pilot.py')], cwd=ROOT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES='-1'),
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            save('PILOT_AUDIT_EXECUTION.json', dict(exit_code=result.returncode,
                utc=datetime.now(timezone.utc).isoformat()))
            return
        time.sleep(20)
    save('PILOT_AUDIT_WAITER_TIMEOUT.json', dict(utc=datetime.now(timezone.utc).isoformat(),
        message='No audit started: complete producer receipts were not present within one hour'))


def launch():
    verify()
    assert not (OUT/'PILOT_AUDIT_WAITER_LAUNCH.json').exists()
    os.umask(0o077)
    with (OUT/'audit_waiter.log').open('x') as log:
        process = subprocess.Popen(['bash', str(ROOT/'scripts/run_jarvis_python.sh'),
            str(Path(__file__).resolve()), 'wait'], cwd=ROOT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='-1'), stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(pid=process.pid, utc=datetime.now(timezone.utc).isoformat(),
                   max_wait_seconds=3600, action='Run one reviewed independent audit')
    save('PILOT_AUDIT_WAITER_LAUNCH.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['launch', 'wait'])
    {'launch': launch, 'wait': wait}[parser.parse_args().action]()
