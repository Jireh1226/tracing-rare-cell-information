"""No-fit audit of row identity coupling; only new-directory receipts are written."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path('/work/rare-cell-study')
OUT = ROOT/'h1_followup_2026-11-16'
OLD = ROOT/'primary_resolution_2026-11-15'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def aligned_low(low, high):
    """Keep high's slots; align common IDs and sort each arm's unmatched slots."""
    low, high = np.asarray(low), np.asarray(high)
    assert len(low) == len(high) == len(set(low)) == len(set(high))
    common, _, high_pos = np.intersect1d(low, high, return_indices=True)
    result = np.empty_like(low)
    result[high_pos] = common
    remaining = np.setdiff1d(np.arange(len(high)), high_pos)
    result[remaining] = np.setdiff1d(low, high)
    assert np.array_equal(np.sort(result), np.sort(low))
    assert (result == high).sum() == len(common)
    return result


def toy():
    cases = [([1,3,4,8,9], [1,2,4,7,9]), ([1,2,3],[1,2,3]),
             ([1,2,3],[4,5,6])]
    for low, high in cases:
        low, high = np.array(low), np.array(high)
        aligned = aligned_low(low, high)
        permutations = list(itertools.permutations(range(len(low))))
        old_orders = {tuple(low[list(p)]) for p in permutations}
        new_orders = {tuple(aligned[list(p)]) for p in permutations}
        assert old_orders == new_orders and len(old_orders) == len(permutations)
        for p in permutations:
            lo, hi = aligned[list(p)], high[list(p)]
            assert np.array_equal(np.sort(lo[lo == hi]), np.intersect1d(low, high))
            assert (lo == hi).sum() == len(np.intersect1d(low, high))
    return {'cases':len(cases),'status':'PASS',
            'scope':'Exact finite permutation bijection; not literal PRNG seed-mixture equivalence'}


def main():
    assert Path.cwd().resolve() == ROOT
    assert not (OUT/'PAIRING_AUDIT.json').exists()
    lock = json.loads((OLD/'LOCK.json').read_text())
    receipts = []
    sources = {}
    for name in ['scripts/study_core.py','scripts/train_ae.py']:
        sources[name] = sha(ROOT/name)
        assert sources[name] == lock['hashes'][name]
    for fold in range(3):
        for seed in range(10000,10040):
            path = OLD/f'samples/f{fold}_s{seed}.npz'
            digest = sha(path)
            assert digest == lock['sample_hashes'][str(path.relative_to(ROOT))]
            samples = np.load(path)
            low, high = samples['low'], samples['high']
            common, low_idx, high_idx = np.intersect1d(low,high,return_indices=True)
            assert len(low)==len(high)==20000 and len(common)==19100
            mapped = aligned_low(low,high)
            rng = np.random.default_rng(seed+70000)
            shares = []
            for epoch in range(1,6):
                order = rng.permutation(20000)
                inverse = np.empty(20000,dtype=int)
                inverse[order] = np.arange(20000)
                shares.append(float(np.mean(inverse[low_idx]//512 == inverse[high_idx]//512)))
                assert (mapped[order] == high[order]).sum()==19100
            assert sha(path)==digest
            receipts.append(dict(fold=fold,seed=seed,sample_sha256=digest,shared=19100,
                equal_sorted_positions=int((low==high).sum()),
                shared_same_minibatch_fractions_first5epochs=shares,
                aligned_shared_same_minibatch_fraction=1.,
                aligned_low_sha256=hashlib.sha256(mapped.tobytes()).hexdigest()))
    position=np.array([r['equal_sorted_positions']/19100 for r in receipts])
    batches=np.array([x for r in receipts for x in r['shared_same_minibatch_fractions_first5epochs']])
    result=dict(status='PASS',new_fits=0,toy=toy(),source_hashes=sources,
        sample_pairs=120,epochs_per_pair=5,records=receipts,
        original_shared_same_position=dict(mean=float(position.mean()),min=float(position.min()),max=float(position.max())),
        original_shared_same_minibatch=dict(mean=float(batches.mean()),min=float(batches.min()),max=float(batches.max())),
        aligned_shared_same_position=1.,aligned_shared_same_minibatch=1.,
        scope='Coupling opportunity only. Final-model covariance benefit untested.',script_sha256=sha(__file__))
    with (OUT/'PAIRING_AUDIT.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))


if __name__=='__main__':
    main()
