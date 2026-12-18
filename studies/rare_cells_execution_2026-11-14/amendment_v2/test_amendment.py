import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE.parent))
from common import geometry, save, zero_replacement


def test_orthogonal_and_zero_columns():
    W = np.array([[1.,0,0],[0,1,0]])
    g = geometry(W,[0,1,2])
    np.testing.assert_allclose(g['D'],[1,1,0])
    np.testing.assert_allclose(g['leverage'],[1,1,0])


def test_no_d_over_G_floor():
    W = np.array([[.001,1.]])
    g = geometry(W,[0,1])
    assert g['D'][0] < 1e-5 and W.shape[0]/W.shape[1] == .5


def test_leverage_and_D_bounds():
    rng = np.random.default_rng(211)
    for d in [1,2,8]:
        W = rng.normal(size=(d,20)) * rng.lognormal(size=20)
        g = geometry(W,np.arange(20))
        assert np.all(g['D'] <= g['leverage']+1e-9)
        np.testing.assert_allclose(g['all_leverage_sum'],d,atol=1e-8)


def test_restricted_and_global_scale():
    W = np.array([[1.,.5,10.],[0,.5,2.]])
    g, h = geometry(W,[0,1]), geometry(3*W,[0,1])
    np.testing.assert_allclose(g['D'],h['D'])
    assert np.all(g['restricted_D'] >= g['D'])
    assert np.all(g['outside_fraction'] > 0)


def test_zero_replacement_keeps_size_and_exclusions():
    labels = np.array(['cDC2']*5 + ['B']*20 + ['C']*20)
    donors = np.array(['d1','d2','d3']*15)
    eligible = np.arange(40)
    low = np.array([0,1,5,6,7,8,25,26,27,28])
    a, added = zero_replacement(low,eligible,labels,donors,1)
    b, _ = zero_replacement(low,eligible,labels,donors,1)
    np.testing.assert_array_equal(a,b)
    assert len(a) == 10 and len(added) == 2
    assert np.isin(low[2:],a).all() and np.max(a) < 40


def test_numpy_metadata_json(tmp_path):
    p = tmp_path / 'result.json'
    save(p,{'flag':np.bool_(True),'n':np.int64(3),'x':np.array([1.,2.])})
    assert json.loads(p.read_text()) == {'flag':True,'n':3,'x':[1.,2.]}
