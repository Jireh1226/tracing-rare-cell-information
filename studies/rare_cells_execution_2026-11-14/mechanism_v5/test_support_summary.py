import numpy as np
import pandas as pd
from score_support import contrast_table
from score_output_loss import score


def test_interaction_and_diagonal():
    rows=[]
    for seed in range(5):
        for support,mass,value in [(100,.005,1),(100,.05,3),(1000,.005,4),(1000,.05,9)]:
            rows.append(dict(seed=seed,support=support,mass=mass,gene='X',value=value+.01*seed))
    out=contrast_table(pd.DataFrame(rows),['gene'],['value']).set_index('contrast')
    expected={'support_at_low_mass':3,'support_at_high_mass':6,'mass_at_low_support':2,
        'mass_at_high_support':5,'interaction':3,'high_support_low_mass_minus_low_support_high_mass':1}
    for name,value in expected.items():np.testing.assert_allclose(out.loc[name,'mean'],value)


def test_empty_zero_stratum_remains_missing():
    result=score(np.array([1.,2.,3.]),np.array([1.1,2.2,2.9]),1.5)
    assert result['n_zero']==0 and result['n_positive']==3
    assert np.isnan(result['zero_mse'])
    assert np.isfinite(result['positive_mse'])
