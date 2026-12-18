"""Planning table only, available after the independently audited pilot passes.

No fresh fitting, no automatic sample-size selection, no outcome/sign gate.
The chi-square SD inflation is an IID-normal planning sensitivity, not a
certified conditional bound after historical-development selection.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import chi2, t

ROOT = Path('/work/rare-cell-study')
OUT = ROOT / 'h1_followup_2026-11-16'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def half_width(sd, n, coverage):
    return float(t.ppf((1+coverage)/2, n-1) * sd/np.sqrt(n))


def minimum_n(sd, coverage, resolution):
    for n in range(2, 20001):
        if half_width(sd, n, coverage) <= resolution:
            return n
    return None


def main():
    assert Path.cwd().resolve() == ROOT
    inputs = [OUT/'PILOT_RESULTS.json', OUT/'PILOT_INDEPENDENT_AUDIT.json',
              OUT/'PILOT_DONE.json', OUT/'PILOT_LOCK.json', Path(__file__)]
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in inputs}
    result = json.loads(inputs[0].read_text())
    audit = json.loads(inputs[1].read_text())
    done = json.loads(inputs[2].read_text())
    assert audit['status'] == 'PASS' and result['status'] == done['status'] == 'complete'
    assert audit['results_sha256'] == done['results_sha256'] == sha(inputs[0])
    assert audit['lock_sha256'] == done['lock_sha256'] == result['lock_sha256'] == sha(inputs[3])
    assert result['gate_passed'] and audit['gate_passed']
    assert result['seeds'] == list(range(10000, 10008))
    assert len(result['aligned_contrasts']) == 8
    sd = float(np.std(result['aligned_contrasts'], ddof=1))
    np.testing.assert_allclose(sd, result['aligned_sd'], rtol=1e-12, atol=1e-15)
    assert sd > 0 and np.isfinite(sd)
    multiplier = float(np.sqrt(7/chi2.ppf(.05, 7)))
    # Six fits per new seed: high/low in each of three donor folds. Pilot high
    # times are historical and may differ because system load can change.
    seconds_per_seed = (result['total_new_fit_cpu_seconds']+
                        result['baseline_high_fit_seconds'])/8
    assumptions = {'pilot_SD':sd, 'normal_pivot_inflated_SD':sd*multiplier,
                   'old_unaligned_SD':0.00037432794554982245}
    grid = []
    for label, sigma in assumptions.items():
        for coverage in [.95, .975, .99]:
            for resolution in [.0001, .00005, .000025]:
                n = minimum_n(sigma, coverage, resolution)
                grid.append(dict(variance_scenario=label, sd=sigma, coverage=coverage,
                    planned_half_width=resolution, minimum_seed_count=n,
                    fits=6*n if n else None,
                    four_worker_hours=n*seconds_per_seed/4/3600 if n else None))
    fixed = []
    for n in [40, 80, 120, 160, 240, 320]:
        fixed.append(dict(seeds=n, fits=6*n,
            four_worker_hours=n*seconds_per_seed/4/3600,
            half_widths={label:{str(c):half_width(sigma,n,c) for c in [.95,.975,.99]}
                         for label,sigma in assumptions.items()}))
    output = dict(status='planning_only', source_hashes=hashes,
        pilot_seed_units=8, nominal_normal_SD_multiplier=multiplier,
        seconds_per_new_seed=seconds_per_seed, grid=grid, fixed_N_scenarios=fixed,
        restrictions=['No N or coverage level is automatically selected',
            'No mean, sign or p-value was used by this calculation',
            'Normal-pivot inflation is not certified coverage after historical selection',
            'Projected half-widths are not assurance that realized intervals meet the targets',
            'Resolution targets are computational precision scenarios, not equivalence margins',
            'No finite N guarantees a sign decision at a zero or sufficiently small effect',
            'Four-worker times are approximations from historical/current wall times',
            'Any new result remains separate from old five and forty seeds and this pilot'])
    assert all(sha(ROOT/p)==digest for p,digest in hashes.items())
    with (OUT/'PRECISION_PLANNING.json').open('x') as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
    print(json.dumps(output, allow_nan=False))


if __name__ == '__main__':
    main()
