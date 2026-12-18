"""Bounded resource timing of the unchanged fitter on CPU, not a result arm."""
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from build_raw_cache import ROOT, save_json, sha256
from train_ae import fit_ae


def main():
    assert Path.cwd().resolve() == ROOT
    assert not torch.cuda.is_available(), 'Hide GPUs for this CPU-only timing process'
    torch.set_num_threads(4)
    destination = ROOT/'results/cpu_resource_timing_v1'
    destination.mkdir(exist_ok=False)
    data = ROOT/'data/processed/fold_0'
    x = sparse.load_npz(data/'expression_log1p.npz')
    parts = np.load(data/'partitions.npz')
    samples = np.load(data/'samples_seed_0.npz')
    train, val = x[samples['low']].toarray(), x[parts['validation']].toarray()
    records = []
    for width in [8, 128]:
        start = time.monotonic()
        fit = fit_ae(train, val, width, 98765, True, destination/f'd{width}',
            epochs=20, device='cpu', metadata={'purpose': 'resource timing only; not H1/H2',
                                             'CPU_threads': 4})
        history = [json.loads(line) for line in
                   (destination/f'd{width}/history.jsonl').read_text().splitlines()]
        epoch_seconds = (history[-1]['seconds']-history[5]['seconds'])/15
        records.append({'width': width, 'wall_seconds': time.monotonic()-start,
                        'steady_epoch_seconds': epoch_seconds,
                        'estimated_400_epoch_fit_seconds': 400*epoch_seconds,
                        'config_sha256': fit['config_sha256']})
    estimate = 1.5*400*(90*records[0]['steady_epoch_seconds']+
                         45*records[1]['steady_epoch_seconds'])
    report = {'scope': 'timing only; no held-out tests; no scientific decision uses losses',
        'threads': 4, 'device': 'cpu', 'records': records,
        '135_fit_buffered_seconds_estimate_excludes_PCA_and_readouts': estimate,
        'source_sha256': sha256(Path(__file__)),
        'fitter_sha256': sha256(ROOT/'scripts/train_ae.py'),
        'no_automatic_device_change': True}
    save_json(destination/'SUMMARY.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
