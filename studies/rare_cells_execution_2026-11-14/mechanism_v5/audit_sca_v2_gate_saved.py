"""Independent audit of saved SCA v2 numerical-gate artifacts; no expression input."""
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom


HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folder = HERE / 'sca_v2_audit'
    source = folder / 'SUMMARY.json'
    summary = json.loads(source.read_text())
    start = json.loads((folder / 'START.json').read_text())
    assert summary['input_hashes'] == start['input_hashes']
    expected = {(f, s, c) for f in range(3) for s in range(5) for c in ('low', 'high')}
    records = summary['records']
    assert len(records) == 30
    assert {(r['fold'], r['seed'], r['condition']) for r in records} == expected
    expected_names = {f'f{f}_s{s}_{c}.npz' for f, s, c in expected}
    assert {p.name for p in folder.glob('*.npz')} == expected_names
    reports = []
    max_cp_difference = 0.0
    thresholds = (.001, .01, .05, .1, .5)
    for record in records:
        f, s, c = record['fold'], record['seed'], record['condition']
        path = folder / f'f{f}_s{s}_{c}.npz'
        assert sha(path) == record['arrays_sha256']
        ci = ('low', 'high').index(c)
        with np.load(path, allow_pickle=False) as arrays:
            assert set(arrays.files) == {'estimate_rows', 'estimate_minp', 'gate1_rows',
                                        'gate1_minp', 'gate2_rows', 'gate2_minp'}
            # Recompute the through-origin fit directly from saved raw minima.
            estimate_minimum = arrays['estimate_minp']
            assert estimate_minimum.shape == (1000,)
            assert np.isfinite(estimate_minimum).all()
            assert np.all((estimate_minimum >= 0) & (estimate_minimum <= 1))
            ordered = np.sort(estimate_minimum)
            xx = -np.log1p(-np.minimum(ordered, 1 - np.finfo(float).eps))
            yy = -np.log1p(-np.arange(1000) / 1000)
            coefficient = math.fsum(float(a*b) for a, b in zip(xx, yy)) / math.fsum(float(a*a) for a in xx)
            exponent = max(1, math.ceil(coefficient))
            assert exponent == record['exponent']
            # Reproduce all declared random streams, not only their seeds.
            seed_rng = lambda stream: np.random.default_rng(np.random.SeedSequence([936821, f, s, ci, stream]))
            declared_estimate = seed_rng(0).integers(0, 20000, size=(1000, 6))
            np.testing.assert_array_equal(arrays['estimate_rows'], declared_estimate)
            streams = {}
            for stream in (1, 2):
                rows = arrays[f'gate{stream}_rows']
                minimum = arrays[f'gate{stream}_minp']
                assert rows.shape == (5000, 6) and minimum.shape == (5000,)
                assert rows.dtype.kind in 'iu' and np.all((rows >= 0) & (rows < 20000))
                assert np.isfinite(minimum).all() and np.all((minimum >= 0) & (minimum <= 1))
                rng = seed_rng(stream)
                declared = (np.stack([rng.choice(20000, size=6, replace=False) for _ in range(5000)])
                            if stream == 1 else rng.integers(0, 20000, size=(5000, 6)))
                np.testing.assert_array_equal(rows, declared)
                duplicate_rows = int(np.sum(np.any(np.diff(np.sort(rows, axis=1), axis=1) == 0, axis=1)))
                if stream == 1:
                    assert duplicate_rows == 0
                # Long-double evaluation independently checks the correction/counts.
                with np.errstate(divide='ignore'):
                    corrected = -np.expm1(np.longdouble(exponent) * np.log1p(-minimum.astype(np.longdouble)))
                assert np.isfinite(corrected).all()
                assert np.all((corrected >= 0) & (corrected <= 1))
                order = np.argsort(minimum)
                assert np.all(np.diff(corrected[order]) >= 0)
                counts = {str(t): int(np.count_nonzero(corrected <= np.longdouble(t))) for t in thresholds}
                saved = record['rates'][str(stream)]
                assert counts == saved['counts'] and saved['trials'] == 5000
                assert saved['replacement'] == (stream == 2)
                for t, hits in counts.items():
                    assert saved['rates'][t] == hits / 5000
                # Invert the binomial CDF rather than calling the gate's beta quantile.
                hits = counts['0.05']
                upper = (1.0 if hits == 5000 else brentq(
                    lambda p: binom.cdf(hits, 5000, p) - .05/30,
                    0.0, 1.0, xtol=1e-14, rtol=1e-14))
                difference = abs(upper - saved['upper_05_simultaneous'])
                max_cp_difference = max(max_cp_difference, difference)
                assert difference < 1e-11
                streams[str(stream)] = dict(counts=counts, upper_05_simultaneous=upper,
                                            within_neighborhood_duplicate_rows=duplicate_rows,
                                            assignments_match_declared_seed=True)
            assert not np.array_equal(arrays['gate1_rows'], arrays['gate2_rows'])
            assert not np.array_equal(arrays['estimate_rows'], arrays['gate1_rows'][:1000])
            assert not np.array_equal(arrays['estimate_rows'], arrays['gate2_rows'][:1000])
            passed = streams['1']['upper_05_simultaneous'] <= .06
            assert passed == record['passed']
            reports.append(dict(fold=f, seed=s, condition=c, arrays_sha256=sha(path),
                                exponent=exponent, regression_coefficient=coefficient,
                                passed=passed, streams=streams))
    assert summary['status'] == ('passed' if all(r['passed'] for r in reports) else 'failed')
    result = dict(
        status='passed', utc=datetime.now(timezone.utc).isoformat(), records_checked=30,
        checks=['All expected NPZ files, hashes, shapes and record coverage',
                'Exponent recomputed from saved estimation minima',
                'All assignment arrays reproduced from specified independent RNG streams',
                'No repeated indices within any without-replacement gate neighborhood',
                'Long-double corrected probabilities, monotonicity, all tail counts and rates',
                'Simultaneous upper bounds independently inverted from binomial CDF',
                'Per-pool eligibility decisions and final aggregate status'],
        max_cp_absolute_difference=max_cp_difference,
        exponent_range=[min(r['exponent'] for r in reports), max(r['exponent'] for r in reports)],
        max_primary_cp_upper=max(r['streams']['1']['upper_05_simultaneous'] for r in reports),
        scope='Saved artifact numerical audit only; raw expression-to-minimum-p computation was not rerun. No biological fits or classifier outcomes accessed.',
        limitations='Distinct reproducible pseudorandom streams are verified; this is not a statistical proof of RNG independence or exact nominal calibration.',
        source_hashes={str(p.relative_to(HERE)): sha(p) for p in
                       (source, folder/'START.json', HERE/'SCA_V2_SPEC.md', Path(__file__))},
        records=reports)
    output = HERE / 'SCA_V2_GATE_AUDIT.json'
    assert not output.exists(), 'Preserve completed audit'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('status', 'records_checked', 'max_cp_absolute_difference',
                                          'exponent_range', 'max_primary_cp_upper')}))


if __name__ == '__main__':
    main()
