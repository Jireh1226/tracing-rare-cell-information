import numpy as np
import torch
from reencoding import Reencoder, fit_linear_grid


def test_reencoding_shapes_sparsity_and_untied_gradients():
    torch.manual_seed(3)
    model = Reencoder(8, 2, expanded=12)
    np.testing.assert_array_equal(model.encoder.detach().numpy(), model.decoder.detach().numpy())
    assert model.encoder.data_ptr() != model.decoder.data_ptr()
    x = torch.randn(20, 8)
    h = model.encode(x)
    assert h.shape == (20, 12) and ((h > 0).sum(1) <= 2).all()
    loss = (model(x)-x).square().mean()
    loss.backward()
    assert torch.isfinite(model.encoder.grad).all()
    assert torch.isfinite(model.decoder.grad).all()
    assert not torch.allclose(model.encoder.grad, model.decoder.grad)


def test_random_dense_and_sparse_share_initial_weights():
    torch.manual_seed(7)
    dense = Reencoder(8)
    torch.manual_seed(7)
    sparse = Reencoder(8, 2)
    assert torch.equal(dense.encoder, sparse.encoder)


def test_secondary_selection_cannot_use_test_labels(tmp_path):
    rng = np.random.default_rng(1)
    features = rng.normal(size=(100, 8)).astype(np.float32)
    labels = features[:, 0] > 0
    train, val = np.arange(50), np.arange(50, 75)
    related = np.ones(100, dtype=bool)
    scores1, _ = fit_linear_grid(features, labels, train, val, related, [.01, 1, 100], tmp_path/'first')
    corrupted = labels.copy()
    corrupted[75:] = ~corrupted[75:]
    scores2, _ = fit_linear_grid(features, corrupted, train, val, related, [.01, 1, 100], tmp_path/'second')
    np.testing.assert_array_equal(scores1, scores2)
