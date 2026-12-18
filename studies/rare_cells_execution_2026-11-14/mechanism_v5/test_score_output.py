import numpy as np
import pandas as pd
from summarize_output import contrasts,panels
from score_output_loss import basis,marker_excluded,affine_fit,score


def test_factorial_contrasts():
    rows=[dict(seed=s,m=m,c=c,gene='A',value=100+s+2*m+3*c+7*m*c)
          for s in range(5) for m in [0,1] for c in [0,1]]
    a=contrasts(pd.DataFrame(rows),['gene'],['value']).set_index('contrast')
    expected=dict(marker_at_c0=2,marker_at_c1=9,other_at_m0=3,other_at_m1=10,
                  whole_minus_uniform=12,marker_minus_other=-1,interaction=7)
    for name,value in expected.items():
        assert a.loc[name,'mean']==value and a.loc[name,'low']==value and a.loc[name,'high']==value


def test_equal_donor_panel_averaging():
    rows=[]
    for d,n,value in [('one',3,1.),('two',100,5.)]:
        for gene in ['A','B']:rows.append(dict(seed=0,m=0,c=0,donor=d,gene=gene,n=n,value=value))
    a=panels(pd.DataFrame(rows),['seed','m','c'],['value'],'donor')
    assert (a.value==3).all()


def test_context_code_and_refitted_readout():
    rng=np.random.default_rng(85);W=rng.normal(size=(3,5));Q=basis(W)
    x=rng.normal(size=(100,5));y=x[:,1];z=x@Q.T
    context=marker_excluded(z,y,Q[:,1]);xx=x.copy();xx[:,1]=0
    np.testing.assert_allclose(context,xx@Q.T,atol=1e-14)
    target=2*z[:,0]-z[:,1]+3;beta,intercept,_=affine_fit(z,target[:,None],np.full(100,.01))
    np.testing.assert_allclose((z@beta+intercept).ravel(),target,atol=1e-12)


def test_empty_positive_stratum_has_no_invented_interval():
    a=score(np.zeros(10),np.ones(10),1.)
    assert np.isnan(a['positive_mse']) and a['n_positive']==0 and a['zero_mse']==1
    assert np.isnan(score(np.ones(10),np.zeros(10),0.)['zero_mse'])
    rows=[dict(seed=s,m=m,c=c,gene='A',value=np.nan)
          for s in range(5) for m in [0,1] for c in [0,1]]
    result=contrasts(pd.DataFrame(rows),['gene'],['value'])
    assert (result.n==0).all() and result['mean'].isna().all()
