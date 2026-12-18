"""CPU-only algebra checks and an out-of-sample nonlinear counterexample."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '4'
import hashlib
import json
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import legvander

OUT = Path(__file__).resolve().parent

def stats(x, pred, m, standardize=False):
    xc = x - x.mean(0)
    scale = x.std(0) if standardize else np.ones(x.shape[1])
    a = xc / scale
    err = (x - pred) / scale
    ev = np.linalg.eigvalsh(a.T @ a / len(a))[::-1]
    explained = float(np.mean(np.sum(a*a - err*err, axis=1)))
    return {'explained': explained, 'cap_m': float(ev[:m].sum()),
            'cap_m_plus_one': float(ev[:m+1].sum()),
            'excess_m_plus_one': explained-float(ev[:m+1].sum())}

def main():
    assertions = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(200, 12)) * np.linspace(.3, 2, 12) + 3
        z = rng.normal(size=(200, 3))
        for standard in (False, True):
            s = x.std(0) if standard else np.ones(12)
            a = (x-x.mean(0))/s
            u, sv, vt = np.linalg.svd(a, full_matrices=False)
            exact = (u[:, :3]*sv[:3]) @ vt[:3] * s + x.mean(0)
            p = np.c_[z, np.ones(len(z))] @ np.linalg.lstsq(np.c_[z, np.ones(len(z))], x, rcond=None)[0]
            q, r = stats(x, exact, 3, standard), stats(x, p, 3, standard)
            assert np.isclose(q['explained'], q['cap_m'], atol=1e-11)
            assert r['explained'] <= r['cap_m']+1e-10
            assert q['cap_m'] <= q['cap_m_plus_one']+1e-12
            assertions += 3
    controls = []
    for seed in range(5):
        rng = np.random.default_rng(100+seed)
        tr, te = rng.uniform(-1, 1, 2000), rng.uniform(-1, 1, 5000)
        # Six nonnegative measurements of ONE scalar, fixed before testing.
        xtr, xte = 1+legvander(tr, 6)[:, 1:], 1+legvander(te, 6)[:, 1:]
        ztr, zte = xtr[:, 0]-1, xte[:, 0]-1
        coef = np.linalg.lstsq(legvander(ztr, 6), xtr, rcond=None)[0]
        pred = legvander(zte, 6) @ coef
        q = stats(xte, pred, 1, True)
        assert np.max(np.abs(pred-xte)) < 1e-10
        assert q['excess_m_plus_one'] > 3.5
        assert np.min(xte) >= 0
        controls.append({'seed':seed, **q, 'max_prediction_error':float(np.max(np.abs(pred-xte)))})
        assertions += 3
    result = {'status':'passed', 'assertions':assertions, 'counterexample':controls,
              'encoder':'W=[1,0,0,0,0,0]; centering z is absorbed in the decoder',
              'readout':'degree-6 polynomial fitted only on 2000 training draws; 5000 held-out draws',
              'meaning':'Positive linear-cap excess does not require multiple nonzero input feature directions in the encoder.',
              'limit':'Not a tied-ReLU-own-decoder counterexample; does not disprove biological superposition.',
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/'BOUND_CHECK.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
