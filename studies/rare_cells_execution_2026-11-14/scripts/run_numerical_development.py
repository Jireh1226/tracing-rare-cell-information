"""Declared numerical gate: natural-frequency train/validation only."""
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from build_raw_cache import ROOT, save_json, sha256
from study_core import synthetic_data, weighted_pca
from train_ae import fit_ae


def main():
    assert Path.cwd().resolve()==ROOT and ROOT.stat().st_uid==os.getuid()
    out = ROOT/'results/numerical_development_v1'
    out.mkdir(exist_ok=True)
    folder = ROOT/'data/processed/fold_0'
    expression = sparse.load_npz(folder/'expression_log1p.npz')
    rows = np.load(folder/'width_sample_100.npy')
    validation = np.load(folder/'partitions.npz')['validation']
    x = expression[rows].toarray()
    v = expression[validation].toarray()
    timer = time.monotonic()
    W,b,eigenvalues,optimum = weighted_pca(x,32)
    mean_error = float(((x-x.mean(0))**2).mean(dtype=np.float64))
    pca_seconds = time.monotonic()-timer
    np.savez_compressed(out/'pca_reference.npz',W=W,b=b,eigenvalues=eigenvalues)
    pca_info = {'train_mse':optimum,'mean_train_mse':mean_error,'seconds':pca_seconds}
    save_json(out/'pca_reference.json',pca_info)
    print(json.dumps({'PCA':pca_info}),flush=True)
    results = {}
    for relu in [False,True]:
        name = 'relu' if relu else 'linear'
        results[name] = fit_ae(x,v,32,100,relu,out/name,
            metadata={'scope':'numerical development only; no test/geometry/readout',
                      'fold':0,'natural_sample_sha256':sha256(folder/'width_sample_100.npy')})
    denominator = mean_error-optimum
    gap = (results['linear']['final_train_mse']-optimum)/denominator
    selected_gap = (results['linear']['selected_train_mse']-optimum)/denominator
    synth = synthetic_data(909)
    for repeat in [0,1]:
        fit_ae(synth['high'],synth['validation'],8,909,True,out/f'repeat_{repeat}',epochs=5,
               metadata={'scope':'synthetic repeatability only'})
    a = np.load(out/'repeat_0/selected.npz')
    b0 = np.load(out/'repeat_1/selected.npz')
    largest = max(float(np.max(np.abs(a[k]-b0[k]))) for k in ['W','b'])
    summary = {'scope':'natural-frequency numerical development, no H1/H2 results',
               'pca':pca_info,'fits':results,'final_linear_relative_excess':gap,
               'selected_linear_relative_excess':selected_gap,'optimization_gate':gap<.05,
               'repeatability_max_parameter_difference':largest,'repeatability_gate':largest<=1e-6}
    save_json(out/'SUMMARY.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
