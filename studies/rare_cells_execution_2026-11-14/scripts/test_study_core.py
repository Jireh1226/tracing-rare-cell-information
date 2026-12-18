import numpy as np
import pytest
import torch

from study_core import (TiedAE, allocate, cross_term_outputs, dimensionality,
                        paired_draws, restored_weights, squared_loss,
                        synthetic_data, weighted_pca)


def test_tied_forward_and_gradients():
    torch.manual_seed(6)
    m = TiedAE(12,3).double()
    x = torch.rand(9,12,dtype=torch.float64)
    explicit = torch.relu(x @ m.W.T @ m.W + m.b)
    torch.testing.assert_close(m(x), explicit)
    assert list(dict(m.named_parameters())) == ['W','b']
    loss = squared_loss(m(x),x)
    loss.backward()
    assert torch.isfinite(m.W.grad).all() and torch.isfinite(m.b.grad).all()


def test_linear_activation_only_difference():
    a,b = TiedAE(4,2),TiedAE(4,2,relu=False)
    b.load_state_dict(a.state_dict())
    x = torch.randn(10,4)
    torch.testing.assert_close(a(x),torch.relu(b(x)))


def test_weight_share_and_batch_objective():
    mask = np.arange(20000) < 100
    w = restored_weights(mask)
    assert w.mean() == pytest.approx(1)
    assert w[mask].sum()/w.sum() == pytest.approx(.05)
    np.testing.assert_allclose(w[mask],10)
    errors = torch.tensor([[1.],[2.],[3.],[4.]])
    weights = torch.tensor([10.,1.,1.,1.])
    full = squared_loss(errors,torch.zeros_like(errors),weights)
    chunks = sum(squared_loss(errors[i:i+2],torch.zeros_like(errors[i:i+2]),weights[i:i+2]) for i in [0,2])/2
    torch.testing.assert_close(full,chunks)


def test_dimensionality_orthogonal_duplicate_zero():
    W = np.array([[1.,0.,0.,1.],[0.,2.,0.,0.]])
    d,n = dimensionality(W)
    np.testing.assert_allclose(d,[.5,1,0,.5])
    np.testing.assert_allclose(n,[1,2,0,1])
    gram = W.T @ W
    direct = np.divide(np.diag(gram)**2,(gram**2).sum(1),out=np.zeros(4),where=(gram**2).sum(1)>0)
    np.testing.assert_allclose(d,direct)
    np.testing.assert_allclose(dimensionality(W*1e-30)[0],d,rtol=1e-12)


def test_cross_terms_preserve_diagonal():
    rng = np.random.default_rng(3)
    W,x,b = rng.normal(size=(3,7)),rng.uniform(size=(15,7)),rng.normal(size=7)
    target = np.array([0,2])
    intact, removed, mean_replaced, contribution = cross_term_outputs(x,W,b,target,np.arange(7),False,x.mean(0))
    np.testing.assert_allclose(intact,(x@W.T@W+b)[:,target])
    diagonal = x[:,target] * np.sum(W[:,target]**2,axis=0) + b[target]
    np.testing.assert_allclose(removed,diagonal,atol=1e-12)
    np.testing.assert_allclose(mean_replaced,diagonal+contribution.mean(0),atol=1e-12)


def test_orthogonal_embedding_rotation_preserves_measurements():
    rng = np.random.default_rng(18)
    W = rng.normal(size=(4,13))
    Q,_ = np.linalg.qr(rng.normal(size=(4,4)))
    rotated = Q@W
    np.testing.assert_allclose(rotated.T@rotated,W.T@W,atol=1e-12)
    np.testing.assert_allclose(dimensionality(rotated)[0],dimensionality(W)[0],atol=1e-12)


@pytest.mark.parametrize('weighted',[False,True])
def test_pca_is_affine_linear_objective(weighted):
    rng = np.random.default_rng(8)
    x = rng.normal(size=(50,7))+np.arange(7)
    w = rng.uniform(.1,3,size=50) if weighted else np.ones(50)
    W,b,_,loss = weighted_pca(x,3,w)
    estimate = x@W.T@W+b
    actual = np.average(((estimate-x)**2).mean(1),weights=w)
    assert actual == pytest.approx(loss,abs=1e-12)
    np.testing.assert_allclose(W@W.T,np.eye(3),atol=1e-12)
    model = TiedAE(7,3,False).double()
    with torch.no_grad():
        model.W.copy_(torch.tensor(W)); model.b.copy_(torch.tensor(b))
    norm_w = torch.tensor(w/w.mean())
    squared_loss(model(torch.tensor(x)),torch.tensor(x),norm_w).backward()
    assert torch.linalg.vector_norm(model.W.grad) < 1e-10
    assert torch.linalg.vector_norm(model.b.grad) < 1e-10


def test_sampler_nests_and_preserves_counts():
    labels = np.array(['cDC2']*210+['other']*4000)
    donors = np.array([str(i%4) for i in range(len(labels))])
    rows = np.arange(len(labels))
    for seed in range(5):
        d = paired_draws(rows,donors,labels,2000,seed)
        low,high = d['low'],d['high']
        assert sum(labels[low]=='cDC2') == 10
        assert sum(labels[high]=='cDC2') == 100
        assert set(low[labels[low]=='cDC2']) <= set(high[labels[high]=='cDC2'])
        assert set(high[labels[high]!='cDC2']) <= set(low[labels[low]!='cDC2'])
    with pytest.raises(ValueError):
        allocate(4,{'a':2})


def test_synthetic_pairing():
    d = synthetic_data(0)
    assert np.count_nonzero(d['low'][:,0]) == 12
    assert np.count_nonzero(d['high'][:,0]) == 120
    np.testing.assert_array_equal(d['low'][:,1:],d['high'][:,1:])
    mask = d['low'][:,0]>0
    np.testing.assert_array_equal(d['low'][mask,0],d['high'][mask,0])
    assert d['validation'].shape == (2000,32) and d['test'].shape == (5000,32)
