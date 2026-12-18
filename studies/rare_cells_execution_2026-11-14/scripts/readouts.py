"""Fixed-budget readouts; selection uses validation data only."""
import copy
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch import nn

from build_raw_cache import save_json
from study_core import seed_all


def scaled_features(features, train_rows):
    mean = features[train_rows].mean(0,dtype=np.float64)
    std = features[train_rows].std(0,dtype=np.float64)
    std[std<1e-6] = 1
    return ((features-mean)/std).astype(np.float32),mean,std


def fit_readouts(features, labels, train_rows, val_rows, related_mask, seed, folder):
    """Returns all-row scores after choosing models without test outcomes."""
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    output = folder/'scores.npz'
    if output.exists() and (folder/'selection.json').exists():
        saved = np.load(output)
        return {key:saved[key] for key in saved.files}
    if output.exists() or (folder/'scaler.npz').exists():
        raise RuntimeError(f'Partial readout attempt exists: {folder}; preserve it for review')
    x,mean,std = scaled_features(features,train_rows)
    np.savez_compressed(folder/'scaler.npz',mean=mean,std=std)
    yt = labels[train_rows].astype(int)
    yv = labels[val_rows].astype(int)
    validation_related = related_mask[val_rows]
    assert np.unique(yt).size==2 and np.unique(yv[validation_related]).size==2
    records = []
    best_ap = -np.inf
    best_linear = None
    for C in np.logspace(-4,4,9):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model = LogisticRegression(C=float(C),solver='lbfgs',max_iter=5000,tol=1e-6)
            model.fit(x[train_rows],yt)
        scores = model.decision_function(x[val_rows])
        ap = float(average_precision_score(yv[validation_related],scores[validation_related]))
        record = {'family':'linear','C':float(C),'validation_related_ap':ap,
                  'iterations':model.n_iter_.tolist(),'warnings':[str(w.message) for w in caught]}
        records.append(record)
        if ap>best_ap:
            best_ap = ap
            best_linear = model
            best_linear_record = record
    linear_scores = best_linear.decision_function(x).astype(np.float32)
    np.savez_compressed(folder/'linear.npz',coefficient=best_linear.coef_,intercept=best_linear.intercept_)
    device = 'cuda'
    torch.cuda.set_per_process_memory_fraction(.25)
    xt = torch.tensor(x[train_rows],device=device)
    xv = torch.tensor(x[val_rows],device=device)
    target_t = torch.tensor(yt,dtype=torch.float32,device=device)
    target_v = torch.tensor(yv,dtype=torch.float32,device=device)
    criterion = nn.BCEWithLogitsLoss()
    best_ap = -np.inf
    winner = None
    for lr in [1e-4,1e-3,1e-2]:
        for decay in [0.,1e-4,1e-2]:
            # Shared initialization and sample ordering across hyperparameters
            # and model representations; no seed search.
            seed_all(seed+80000)
            model = nn.Sequential(nn.Linear(x.shape[1],256),nn.ReLU(),nn.Linear(256,1)).to(device)
            opt = torch.optim.Adam(model.parameters(),lr=lr,weight_decay=decay)
            rng = np.random.default_rng(seed+90000)
            best_loss = np.inf
            selected_epoch = -1
            state = None
            curve = []
            for epoch in range(101):
                if epoch:
                    order = rng.permutation(len(train_rows))
                    for start in range(0,len(order),128):
                        index = torch.tensor(order[start:start+128],device=device)
                        opt.zero_grad(set_to_none=True)
                        loss = criterion(model(xt[index]).flatten(),target_t[index])
                        if not torch.isfinite(loss):
                            raise FloatingPointError('Nonfinite readout training loss')
                        loss.backward()
                        opt.step()
                with torch.no_grad():
                    value = float(criterion(model(xv).flatten(),target_v))
                if not np.isfinite(value):
                    raise FloatingPointError('Nonfinite validation loss')
                curve.append(value)
                if value<best_loss:
                    best_loss,selected_epoch = value,epoch
                    state = copy.deepcopy(model.state_dict())
            model.load_state_dict(state)
            with torch.no_grad():
                scores = model(xv).flatten().cpu().numpy()
            ap = float(average_precision_score(yv[validation_related],scores[validation_related]))
            record = {'family':'MLP','learning_rate':lr,'weight_decay':decay,
                      'validation_related_ap':ap,'selected_epoch':selected_epoch,
                      'validation_bce':best_loss,'validation_bce_curve':curve}
            records.append(record)
            if ap>best_ap:
                best_ap = ap
                winner = {key:value.detach().cpu().clone() for key,value in state.items()}
                best_mlp_record = {key:value for key,value in record.items() if key!='validation_bce_curve'}
            del model,opt,state
    model = nn.Sequential(nn.Linear(x.shape[1],256),nn.ReLU(),nn.Linear(256,1)).to(device)
    model.load_state_dict(winner)
    scores = []
    with torch.no_grad():
        for start in range(0,len(x),2048):
            scores.append(model(torch.tensor(x[start:start+2048],device=device)).flatten().cpu().numpy())
    mlp_scores = np.concatenate(scores)
    np.savez_compressed(folder/'mlp.npz',**{key:value.numpy() for key,value in winner.items()})
    save_json(folder/'selection.json',{'linear':best_linear_record,'MLP':best_mlp_record,
                                     'configurations':records,'seed':seed,'tuning_budget_per_family':9,
                                     'selection_scope':'training/validation only'})
    np.savez_compressed(output,linear=linear_scores,mlp=mlp_scores)
    del xt,xv,target_t,target_v,model
    torch.cuda.empty_cache()
    return {'linear':linear_scores,'mlp':mlp_scores}


def ap_with_null(y, scores, permutation_seed):
    y = np.asarray(y,dtype=int)
    scores = np.asarray(scores)
    assert np.unique(y).size==2
    ap = float(average_precision_score(y,scores))
    rng = np.random.default_rng(permutation_seed)
    shuffled = [float(average_precision_score(rng.permutation(y),scores)) for _ in range(100)]
    return {'AP':ap,'prevalence':float(y.mean()),'shuffle_mean_AP':float(np.mean(shuffled)),
            'AP_minus_shuffle':ap-float(np.mean(shuffled)),'shuffle_sd':float(np.std(shuffled,ddof=1)),
            'n':len(y),'positives':int(y.sum()),'permutation_seed':permutation_seed}
