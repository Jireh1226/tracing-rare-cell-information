"""Freeze for Stage 4: hashes the addendum, the data, the folds, the samples, the predictions and every script before any fit.

Refuses to run once a Stage 4 fit exists. Writes stage4/FREEZE_HASHES.json and appends part 4 to FREEZE.txt.
Usage: s4_freeze.py          the freeze
       s4_freeze.py --dry    every check and the text of part 4, nothing written
"""
import io
import json
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone

import fw
import s4_common as s4
import s4_report


def main(dry):
    assert not (s4.S4 / 'fits').exists() and not (s4.S4 / 'reference').exists(), 'a Stage 4 run exists; the freeze comes first'
    assert not (s4.S4 / 'FREEZE_HASHES.json').exists(), 'already frozen'
    record = fw.HERE / 'FREEZE.txt'
    assert 'Part 4' not in record.read_text()
    now = datetime.now(timezone.utc)
    buf = io.StringIO()
    with redirect_stdout(buf):
        s4_report.index_table()                                    # writes stage4/INDEX.json from the spectra files
    scripts = sorted((fw.HERE / 'scripts').glob('s4_*.py')) + [fw.HERE / 'scripts' / n for n in ('s4_eval_after.sh', 'launch_stage4.sh', 'chain_stage4.sh')]
    reused = [fw.HERE / 'scripts' / n for n in ('fw.py', 's2_fit.py', 's2_eval.py', 'run.sh', 'queue.sh')]
    existing = [fw.REVIEW / 'scripts' / n for n in ('common.py', 'd_readouts.py')] + [fw.EXT / 'scripts' / 's2_rarity_grid.py']
    data = sorted(s4.DATA.glob('GSM*')) + [s4.PREP / 'log_cpm.npz', s4.PREP / 'metadata.npz']
    made = [s4.S4 / 'ADDENDUM.md', s4.S4 / 'PREPARE.json', s4.S4 / 'INDEX.json', fw.HERE / 'stage2/FROZEN_VALUES.json',
            fw.HERE / 'logs/stage4_gpu0.list', fw.HERE / 'logs/stage4_gpu1.list']
    samples, spectra = sorted((s4.S4 / 'samples').glob('*.npz')), sorted((s4.S4 / 'spectra').glob('*.json'))
    files = scripts + reused + existing + data + made + samples + spectra
    assert all(p.exists() for p in files), [str(p) for p in files if not p.exists()]
    assert len(samples) == 12 and len(spectra) == 16 and len(data) == 35
    stage2 = json.loads((fw.HERE / 'stage2/FREEZE_HASHES.json').read_text())['files']
    hashes = {str(p): fw.sha(p) for p in files}
    assert all(stage2[str(p)] == hashes[str(p)] for p in reused + existing), 'a file frozen for Stage 2 has changed'
    if not dry:
        fw.write_json(s4.S4 / 'FREEZE_HASHES.json', {'utc': now.isoformat(), 'files': hashes})
    prep = json.loads((s4.S4 / 'PREPARE.json').read_text())
    h = lambda p: hashes[str(p)]
    lines = ['', '4. Part 4: freeze before the Stage 4 (kidney-cancer sections) fits',
             '   Completed %s (%s UTC). No Stage 4 fit existed (stage4/fits and stage4/reference absent).' % (time.strftime('%Y-%m-%d %H:%M %Z'), now.strftime('%Y-%m-%d %H:%M:%S')),
             '   Addendum stage4/ADDENDUM.md  ' + h(s4.S4 / 'ADDENDUM.md'), '   Scripts']
    lines += ['     %-20s %s' % (p.name, h(p)) for p in scripts]
    lines += ['   Earlier scripts reused, unchanged since the Stage 2 freeze: ' + ', '.join(p.name for p in reused + existing),
              '   Data: 33 downloaded files (hashes in stage4/data/DOWNLOAD.txt and in FREEZE_HASHES.json) and',
              '     %-20s %s' % ('log_cpm.npz', h(s4.PREP / 'log_cpm.npz')), '     %-20s %s' % ('metadata.npz', h(s4.PREP / 'metadata.npz')),
              '   Hashed in stage4/FREEZE_HASHES.json (%d files in all), which also covers the 12 sample files, the 16 spectra files and INDEX.json.' % len(files),
              '   FREEZE_HASHES.json  ' + ('(dry run, not written)' if dry else fw.sha(s4.S4 / 'FREEZE_HASHES.json')),
              '   Spots %d, marked %d, border %d, interior %d, without a label %d.' % (prep['spots'], prep['marked_spots'], prep['border_spots'], prep['interior_spots'], prep['unlabelled_spots']),
              '   Frozen values: those of part 2, unchanged.', '   Predictions (stage4/INDEX.json  %s):' % h(s4.S4 / 'INDEX.json')]
    lines += ['     ' + x for x in buf.getvalue().splitlines()] + ['']
    if not dry:
        with record.open('a') as f:
            f.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main('--dry' in sys.argv)
