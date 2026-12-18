import numpy as np
from assays import decomposition, donor_weights, minimax, quadratic


def test_donor_weights():
    w=donor_weights(np.array(['a','a','b']))
    np.testing.assert_allclose(w,[.25,.25,.5])


def test_decomposition():
    y=np.array([[1.,2.],[3.,8.],[5.,4.]])
    p=y*1.2+4
    mse,b,vp,vy,c=decomposition(y,p)
    np.testing.assert_allclose(mse,b+vp+vy-2*c)


def test_affine_feasible():
    z=np.column_stack([np.arange(-5.,6.),np.ones(11)])
    y=2*z[:,0]+3
    target=z[:,0]>0
    qs=[quadratic(z[m],y[m],np.ones(m.sum())) for m in [target,~target]]
    beta,cert=minimax(*qs,[0,0],[1,1])
    assert cert['upper']<1e-10 and cert['gap']<1e-7
    np.testing.assert_allclose(beta,[2,3],atol=1e-10)


def test_threshold_required():
    z=np.column_stack([np.linspace(-2,2,101),np.ones(101)])
    y=np.maximum(z[:,0],0)
    target=z[:,0]>0
    qs=[quadratic(z[m],y[m],np.ones(m.sum())) for m in [target,~target]]
    beta,cert=minimax(*qs,[0,0],[1,1])
    assert cert['lower']>.05 and cert['gap']<1e-7
    assert 0<cert['lam']<1


def test_loose_reference_feasible():
    z=np.column_stack([np.linspace(-2,2,101),np.ones(101)])
    y=np.maximum(z[:,0],0)
    target=z[:,0]>0
    qs=[quadratic(z[m],y[m],np.ones(m.sum())) for m in [target,~target]]
    _,cert=minimax(*qs,[10,10],[1,1])
    assert cert['upper']<0


def test_dual_matches_dense_scalar_search():
    rng=np.random.default_rng(14)
    z=np.column_stack([rng.normal(size=(80,2)),np.ones(80)])
    y=np.maximum(z[:,0]-z[:,1],0)
    t=z[:,0]>0
    qs=[quadratic(z[m],y[m],np.ones(m.sum())) for m in [t,~t]]
    _,cert=minimax(*qs,[.02,.01],[.4,.2])
    lower=[]
    for lam in np.linspace(0,1,2001):
        H=lam*qs[0][0]/.4+(1-lam)*qs[1][0]/.2
        h=lam*qs[0][1]/.4+(1-lam)*qs[1][1]/.2
        c=lam*(qs[0][2]-.02)/.4+(1-lam)*(qs[1][2]-.01)/.2
        lower.append(c-h@np.linalg.solve(H,h))
    assert cert['lower']>=max(lower)-1e-9
    assert cert['lower']-max(lower)<1e-5
