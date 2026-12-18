"""Check that changing held-out rows preserves training statistics and feature order."""
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"studies/rare_cells_execution_2026-11-14/scripts"))
from prepare_data import dispersion_scores, normalize

if __name__=="__main__":
    biggest = 0.0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        raw = rng.poisson(np.geomspace(.1,20,100),size=(300,100))
        train = np.arange(200)
        first = normalize(sparse.csr_matrix(raw))[train]
        x = dispersion_scores(first)
        raw[200:] = rng.poisson(100,size=(100,100))
        second = normalize(sparse.csr_matrix(raw))[train]
        y = dispersion_scores(second)
        np.testing.assert_array_equal(first.toarray(),second.toarray())
        for a,b in zip(x,y):
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-12,equal_nan=True)
            biggest = max(biggest,np.nanmax(abs(a-b)))
        np.testing.assert_array_equal(np.argsort(x[0]),np.argsort(y[0]))
    print(f"All 20 synthetic panels preserved training inputs and feature order. Max absolute difference {biggest:.3g}.")
