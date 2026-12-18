import numpy as np
from scipy import sparse

from gate_audit import source_terms, factorial, summary_row


def test_source_identity_and_cancellation():
    W=np.array([[1.,2.,-2.],[0.,1.,1.]])
    x=sparse.csr_matrix([[1.,2.,2.],[0.,3.,1.]])
    t=source_terms(x,W,np.array([-.5,0.,0.]),np.array([0]))
    np.testing.assert_allclose(t['context'].ravel(),[0.,4.])
    np.testing.assert_allclose(t['positive'].ravel(),[4.,6.])
    np.testing.assert_allclose(t['negative'].ravel(),[-4.,-2.])
    np.testing.assert_allclose(t['pre'].ravel(),[.5,3.5])


def test_linear_prediction_interaction_is_not_loss_interaction():
    d,c,b=np.array([2.]),np.array([3.]),np.array([-1.])
    p,ip=factorial(d,c,b,'identity',np.array([0.]))
    np.testing.assert_allclose(ip,0,atol=1e-12)
    loss={k:(v-1.)**2 for k,v in p.items()}
    np.testing.assert_allclose(loss['full']-loss['self']-loss['context']+loss['bias'],2*d*c)


def test_suppression_without_gate_flip():
    d,c,b=np.array([0.]),np.array([.5]),np.array([-1.])
    p,ip=factorial(d,c,b,'relu',np.array([0.]))
    r=summary_row(np.array([0.]),d,c,c,np.array([0.]),-1.,p,ip,.2)
    assert r['positive_context_closed']==1.
    assert r['self_closed_full_open']==0.
    assert r['prediction_interaction_abs']==0.
    assert r['no_bias_mse']==.25 and r['full_mse']==0.


def test_joint_activation_and_observed_zero_identity():
    d,c,b=np.array([.7,0.]),np.array([.7,.4]),np.array([-1.])
    p,ip=factorial(d,c,b,'relu',np.array([0.]))
    np.testing.assert_allclose(ip,[.4,0.])
    assert p['full'][1]==p['context'][1]
    assert p['self'][1]==p['bias'][1]


def test_rectification_improvement_is_algebraic():
    rng=np.random.default_rng(8)
    y=rng.random(100)
    pre=-rng.random(100)
    np.testing.assert_allclose((y-pre)**2-y**2,pre**2-2*y*pre)
    assert (((y-pre)**2-y**2)>=0).all()


def test_interaction_sign_and_context_gate_containment():
    rng=np.random.default_rng(29)
    d=rng.uniform(0,2,1000)
    c=rng.normal(size=1000)
    b=rng.normal(size=1000)
    p,ip=factorial(d,c,b,'relu',np.zeros(1000))
    assert (ip*c>=-1e-12).all()
    assert not np.any((p['context']>0)&(p['full']==0))


def test_component_identities_on_mixed_and_constant_strata():
    for y in [np.array([0.,0.,1.,2.]),np.ones(4),np.zeros(4)]:
        d=.2*y
        c=np.array([.1,.2,.4,.8])
        p,ip=factorial(d,c,np.array([-.1]),'relu',np.array([.2]))
        r=summary_row(y,d,c,c,np.zeros(4),-.1,p,ip,.3)
        assert r['n']==4
        np.testing.assert_allclose(r['full_mse'],y.var()-r['full_variation_gain']+r['full_bias_squared'])


def test_single_zero_and_zero_reference():
    z=np.zeros(1)
    p,ip=factorial(z,z,np.array([-.2]),'relu',z)
    r=summary_row(z,z,z,z,z,-.2,p,ip,0.)
    assert r['reference_mse']==0 and r['n']==1
    assert r['full_variation_gain']==0
