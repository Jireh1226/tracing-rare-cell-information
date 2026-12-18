"""Completes the freeze before the Stage 2 grid (SPEC.md section 5 and amendment 8).

Refuses to run once a protein-label run exists. Writes stage2/FROZEN_VALUES.json, stage2/INDEX.json (the predictions) and
stage2/FREEZE_HASHES.json (every file the run depends on), then appends part 2 to FREEZE.txt.
Usage: s2_freeze.py
"""
import io
import json
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone

import fw
from common import DATA, RAR, OUT as REVIEW_OUT
import verdicts

S2 = fw.HERE / 'stage2'
AP_MARGIN = 0.05


def main():
    assert not (S2 / 'fits').exists() and not (S2 / 'reference').exists(), 'a protein-label run exists; the freeze comes first'
    assert not (S2 / 'FROZEN_VALUES.json').exists() and not (S2 / 'FREEZE_HASHES.json').exists(), 'already frozen'
    record = fw.HERE / 'FREEZE.txt'
    assert 'Part 2' not in record.read_text()
    now = datetime.now(timezone.utc)
    fw.write_json(S2 / 'FROZEN_VALUES.json', {'m_safe': fw.M_SAFE, 'm_unsafe': fw.M_UNSAFE, 'gap_threshold': fw.GAP_THRESHOLD, 'ap_margin': AP_MARGIN,
                                             'gap_ratio': 'relative to condition A of the same unit, dimension and model', 'frozen_utc': now.isoformat()})
    buf = io.StringIO()
    with redirect_stdout(buf):
        verdicts.index_table()                                            # writes stage2/INDEX.json from the training-side spectra
    scripts = sorted((fw.HERE / 'scripts').glob('*.py')) + sorted((fw.HERE / 'scripts').glob('*.sh'))
    existing = [fw.REVIEW / 'scripts' / n for n in ('common.py', 'd_readouts.py', 'f_weighted_large.py')] + [fw.EXT / 'scripts' / n for n in ('s1_marker_input.py', 's2_rarity_grid.py')]
    data = [DATA / 'log_tcells.npz', DATA / 'metadata.npz', REVIEW_OUT / 'hao_adt_tcells.npz']
    splits = [RAR / f'fold{f}/split.npz' for f in range(4)] + [DATA / f'readouts_fold{f}/split_seed0.npz' for f in range(4)]
    made = [S2 / 'labels_protein.npz', S2 / 'PREPARE.json', S2 / 'INDEX.json', S2 / 'FROZEN_VALUES.json', S2 / 'codepath/CODEPATH_CHECK_fold0.json',
            fw.HERE / 'stage1/CALIBRATION.json', fw.HERE / 'logs/stage2_gpu0.list', fw.HERE / 'logs/stage2_gpu1.list']
    samples, spectra = sorted((S2 / 'samples').glob('*.npz')), sorted((S2 / 'spectra').glob('*.json'))
    files = [fw.HERE / 'SPEC.md'] + scripts + existing + data + splits + made + samples + spectra
    assert all(p.exists() for p in files), [str(p) for p in files if not p.exists()]
    assert len(samples) == 24 and len(spectra) == 24
    hashes = {str(p): fw.sha(p) for p in files}
    fw.write_json(S2 / 'FREEZE_HASHES.json', {'utc': now.isoformat(), 'files': hashes})
    prep = json.loads((S2 / 'PREPARE.json').read_text())
    code = json.loads((S2 / 'codepath/CODEPATH_CHECK_fold0.json').read_text())
    assert code['passed']
    timing = [x for n in ('timing_Vd2_fold0_draw0.log', 'timing_reference_fold0.log') for x in (fw.HERE / 'logs' / n).read_text().splitlines() if x.startswith('TIMING')]
    h = lambda p: hashes[str(p)]
    row = lambda v: ' '.join('%.3f' % x for x in v)
    lines = ['', '2. Part 2: freeze before the Stage 2 grid',
             '   Completed %s (%s UTC).' % (time.strftime('%Y-%m-%d %H:%M %Z'), now.strftime('%Y-%m-%d %H:%M:%S')),
             '   No fit made with protein labels existed and no held-out cell had been scored under protein labels (stage2/fits and',
             '   stage2/reference absent). Outcomes seen: the saved published-label fits of Step 2 (Stage 1), the code-path check on',
             '   published labels, and training-side quantities of the protein-labelled samples.', '',
             '   SHA-256 of SPEC.md with the amendments of 5 December 2026 (section 14):', '     ' + h(fw.HERE / 'SPEC.md'),
             '   Scripts']
    lines += ['     %-20s %s' % (p.name, h(p)) for p in scripts]
    lines += ['   Existing scripts used unchanged'] + ['     %-20s %s' % (p.name, h(p)) for p in existing]
    lines += ['   Input data'] + ['     %-20s %s' % (p.name, h(p)) for p in data]
    lines += ['   Hashed in stage2/FREEZE_HASHES.json (%d files in all): the files above, 8 donor-split files, the gate file, the 24 sample files' % len(files),
              '   (cell identifiers of every training sample), the 24 spectra files, INDEX.json, FROZEN_VALUES.json, the calibration and code-path results.',
              '     FREEZE_HASHES.json   ' + fw.sha(S2 / 'FREEZE_HASHES.json'), '',
              '   Gate thresholds per donor (%s), centred log-ratio antibody value' % ' '.join(prep['donors']),
              '     Vd2 antibody (TCR-V-2):                   ' + row(prep['threshold_vd2']),
              '     Va7.2 antibody (TCR-V-7.2):               ' + row(prep['threshold_va72']),
              '     CD161 antibody among Va7.2-positive cells: ' + row(prep['threshold_cd161_among_va72_positive']),
              '   Gated cells: Vd2+ %d, MAIT %d. Identifiers: stage2/labels_protein.npz  %s' % (prep['Vd2']['cells'], prep['MAIT']['cells'], h(S2 / 'labels_protein.npz')), '',
              '   Frozen values (unchanged by Stage 1): safe when m <= %.1f, unsafe when m >= %.1f, memorised when relative G > %.2f, AP margin %.2f.' % (
                  fw.M_SAFE, fw.M_UNSAFE, fw.GAP_THRESHOLD, AP_MARGIN),
              '   Index formula unchanged: m = (loss share / distinct target cells) * tau^2 / lambda_(d+1).', '',
              '   Predictions: index and band of every condition in every unit, stage2/INDEX.json  ' + h(S2 / 'INDEX.json')]
    lines += ['     ' + x for x in buf.getvalue().splitlines()]
    lines += ['', '   Checks before launch',
              '     Code-path check (conditions A and AW, fold 0, draw 0, published labels): largest relative difference %.1e over %d quantities, passed.' % (
                  code['largest_relative_difference'], len(code['rows']))]
    lines += ['     ' + x for x in timing]
    lines += ['     Predicted cost: about 35 minutes of fitting per unit, about 14 GPU-hours for 24 units. With about 1.4 GPU-hours already used',
              '     (spectra pass, code-path and timing checks) the total stays under the cap of 20, so the ReLU fits at d = 200 are kept.',
              '     GPU ownership is checked by scripts/launch_stage2.sh at launch and written to logs/gpu_before_launch.txt.', '']
    with record.open('a') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
