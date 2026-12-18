"""Freeze for Stage 3: hashes the addendum, the gate, the samples, the predictions and every script before any marrow fit.

Refuses to run once a marrow fit exists. Writes stage3/FREEZE_HASHES.json and appends part 3 to FREEZE.txt.
Usage: s3_freeze.py          the freeze
       s3_freeze.py --dry    every check and the text of part 3, nothing written
"""
import io
import json
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone

import fw
import s3_common as s3
import s3_verdicts


def main(dry):
    assert not (s3.S3 / 'fits').exists() and not (s3.S3 / 'reference').exists(), 'a marrow run exists; the freeze comes first'
    assert not (s3.S3 / 'FREEZE_HASHES.json').exists(), 'already frozen'
    record = fw.HERE / 'FREEZE.txt'
    assert 'Part 3' not in record.read_text()
    now = datetime.now(timezone.utc)
    buf = io.StringIO()
    with redirect_stdout(buf):
        s3_verdicts.index_table()                                  # writes stage3/INDEX.json from the training-side spectra
    scripts = sorted((fw.HERE / 'scripts').glob('s3_*.py')) + [fw.HERE / 'scripts' / n for n in ('s3_eval_after.sh', 'launch_stage3.sh', 'chain_stage3.sh')]
    reused = [fw.HERE / 'scripts' / n for n in ('fw.py', 's2_fit.py', 's2_eval.py', 'run.sh', 'queue.sh')]
    existing = [fw.REVIEW / 'scripts' / n for n in ('common.py', 'd_readouts.py', 'f_weighted_large.py')] + [fw.EXT / 'scripts' / n for n in ('s1_marker_input.py', 's2_rarity_grid.py')]
    data = [s3.H5AD, s3.PREP / 'log_cpm.npz', s3.PREP / 'metadata.npz']
    made = [s3.S3 / 'ADDENDUM.md', s3.S3 / 'labels_cd1c.npz', s3.S3 / 'PREPARE.json', s3.S3 / 'INDEX.json', fw.HERE / 'stage2/FROZEN_VALUES.json',
            fw.HERE / 'logs/stage3_gpu0.list', fw.HERE / 'logs/stage3_gpu1.list']
    samples, spectra = sorted((s3.S3 / 'samples').glob('*.npz')), sorted((s3.S3 / 'spectra').glob('*.json'))
    files = scripts + reused + existing + data + made + samples + spectra
    assert all(p.exists() for p in files), [str(p) for p in files if not p.exists()]
    assert len(samples) == 12 and len(spectra) == 12
    stage2 = json.loads((fw.HERE / 'stage2/FREEZE_HASHES.json').read_text())['files']
    hashes = {str(p): fw.sha(p) for p in files}
    assert all(stage2[str(p)] == hashes[str(p)] for p in reused + existing), 'a file frozen for Stage 2 has changed'
    if not dry:
        fw.write_json(s3.S3 / 'FREEZE_HASHES.json', {'utc': now.isoformat(), 'files': hashes})
    prep = json.loads((s3.S3 / 'PREPARE.json').read_text())
    h = lambda p: hashes[str(p)]
    lines = ['', '3. Part 3: freeze before the Stage 3 (marrow) fits',
             '   Completed %s (%s UTC). No marrow fit existed (stage3/fits and stage3/reference absent).' % (time.strftime('%Y-%m-%d %H:%M %Z'), now.strftime('%Y-%m-%d %H:%M:%S')),
             '   Addendum stage3/ADDENDUM.md  ' + h(s3.S3 / 'ADDENDUM.md'), '   Scripts']
    lines += ['     %-20s %s' % (p.name, h(p)) for p in scripts]
    lines += ['   Stage 2 scripts reused, unchanged since the Stage 2 freeze: ' + ', '.join(p.name for p in reused + existing), '   Data']
    lines += ['     %-48s %s' % (p.name, h(p)) for p in data]
    lines += ['   Hashed in stage3/FREEZE_HASHES.json (%d files in all), which also covers the gate file, the 12 sample files, the 12 spectra files' % len(files),
              '   and INDEX.json.   FREEZE_HASHES.json  ' + ('(dry run, not written)' if dry else fw.sha(s3.S3 / 'FREEZE_HASHES.json')),
              '   Gated cDC2 cells: %d of %d (thresholds per batch in stage3/PREPARE.json and the addendum).' % (prep['gated_cells'], prep['cells']),
              '   Frozen values: those of part 2, unchanged.', '   Predictions (stage3/INDEX.json  %s):' % h(s3.S3 / 'INDEX.json')]
    lines += ['     ' + x for x in buf.getvalue().splitlines()] + ['']
    if not dry:
        with record.open('a') as f:
            f.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main('--dry' in sys.argv)
