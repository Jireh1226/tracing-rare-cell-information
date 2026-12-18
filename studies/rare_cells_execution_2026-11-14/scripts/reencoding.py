"""Fixed-budget secondary re-encodings; no test labels are accepted by fitters."""
import copy
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from torch import nn

from build_raw_cache import save_json
from readouts import scaled_features
from study_core import seed_all


class Reencoder(nn.Module):
    def __init__(self, width, active=None, expanded=256):
        super().__init__()
        decoder = torch.empty(expanded, width)
        nn.init.normal_(decoder, std=width**-.5)
        self.decoder = nn.Parameter(decoder)
        self.encoder = nn.Parameter(decoder.clone())
        self.encoder_bias = nn.Parameter(torch.zeros(expanded))
        self.decoder_bias = nn.Parameter(torch.zeros(width))
        self.active = active

    def encode(self, x):
        h = torch.relu(x @ self.encoder.T + self.encoder_bias)
        if self.active is not None:
            values, indices = torch.topk(h, self.active, dim=1)
            h = torch.zeros_like(h).scatter(1, indices, values)
        return h

    def forward(self, x):
        return self.encode(x) @ self.decoder + self.decoder_bias


def reconstruction(model, x):
    total = 0.
    active = torch.zeros(model.encoder.shape[0], dtype=torch.bool, device=x.device)
    with torch.no_grad():
        for start in range(0, len(x), 2048):
            block = x[start:start+2048]
            code = model.encode(block)
            prediction = code @ model.decoder + model.decoder_bias
            total += float((prediction-block).square().mean()) * len(block)
            active |= (code > 0).any(0)
    return total/len(x), int((~active).sum())


def encode_array(model, x, device):
    with torch.no_grad():
        return np.concatenate([model.encode(torch.tensor(x[start:start+2048], device=device))
            .cpu().numpy() for start in range(0, len(x), 2048)])


def fit_reencoder(features, train_rows, val_rows, seed, active, folder,
                  learned=True, device='cuda'):
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    start = time.monotonic()
    standardized, mean, std = scaled_features(features, train_rows)
    np.savez_compressed(folder/'input_scaler.npz', mean=mean, std=std)
    seed_all(seed+300000)
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.25)
    model = Reencoder(features.shape[1], active).to(device)
    best_state = copy.deepcopy(model.state_dict())
    selected_epoch, best = 0, None
    history = []
    if learned:
        xt = torch.tensor(standardized[train_rows], device=device)
        xv = torch.tensor(standardized[val_rows], device=device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        rng = np.random.default_rng(seed+310000)
        for epoch in range(101):
            gradient_norm = None
            if epoch:
                order = rng.permutation(len(train_rows))
                for first in range(0, len(order), 512):
                    index = torch.tensor(order[first:first+512], device=device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = (model(xt[index])-xt[index]).square().mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite re-encoding loss')
                    loss.backward()
                    if any(not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise FloatingPointError('Nonfinite re-encoding gradient')
                    optimizer.step()
                gradient_norm = float(torch.sqrt(sum((p.grad**2).sum() for p in model.parameters())))
            training_loss, dead = reconstruction(model, xt)
            validation_loss, _ = reconstruction(model, xv)
            if not np.isfinite([training_loss, validation_loss]).all():
                raise FloatingPointError('Nonfinite secondary reconstruction metric')
            history.append({'epoch': epoch, 'training_mse': training_loss,
                            'validation_mse': validation_loss, 'training_dead_features': dead,
                            'last_batch_gradient_norm': gradient_norm})
            if best is None or validation_loss < best:
                best, selected_epoch = validation_loss, epoch
                best_state = copy.deepcopy(model.state_dict())
        del xt, xv, optimizer
    model.load_state_dict(best_state)
    arrays = {key: value.detach().cpu().numpy() for key, value in best_state.items()}
    np.savez_compressed(folder/'selected.npz', **arrays)
    code = encode_array(model, standardized, device)
    details = {'learned': learned, 'active': active, 'expanded': 256, 'seed': seed,
               'selected_epoch': selected_epoch, 'selected_validation_mse': best,
               'selected_training_dead_features': int(((code[train_rows] > 0).sum(0) == 0).sum()),
               'history': history, 'seconds': time.monotonic()-start}
    save_json(folder/'fit.json', details)
    del model, best_state
    if device == 'cuda':
        torch.cuda.empty_cache()
    return code, details


def fit_linear_grid(features, labels, train_rows, val_rows, related, values, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    x, mean, std = scaled_features(features, train_rows)
    np.savez_compressed(folder/'scaler.npz', mean=mean, std=std)
    rows = val_rows[related[val_rows]]
    best, winner, records = -np.inf, None, []
    for C in values:
        attempts = []
        converged = False
        for cap in [5000, 20000]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model = LogisticRegression(C=float(C), solver='lbfgs', max_iter=cap, tol=1e-6)
                model.fit(x[train_rows], labels[train_rows].astype(int))
            converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            attempts.append({'max_iter': cap, 'iterations': model.n_iter_.tolist(),
                             'warnings': [str(w.message) for w in caught]})
            if converged:
                break
        if not converged:
            records.append({'C': float(C), 'attempts': attempts, 'status': 'failed'})
            continue
        ap = float(average_precision_score(labels[rows], model.decision_function(x[rows])))
        record = {'C': float(C), 'attempts': attempts, 'status': 'converged',
                  'validation_related_ap': ap}
        records.append(record)
        if ap > best:
            best, winner, selected = ap, model, record
    if winner is None:
        raise RuntimeError('Every logistic configuration failed; no substitution')
    np.savez_compressed(folder/'selected.npz', coefficient=winner.coef_, intercept=winner.intercept_)
    scores = winner.decision_function(x).astype(np.float32)
    np.savez_compressed(folder/'scores.npz', scores=scores)
    result = {'selected': selected, 'configurations': records,
              'selection_scope': 'training and validation labels only'}
    save_json(folder/'selection.json', result)
    return scores, result
