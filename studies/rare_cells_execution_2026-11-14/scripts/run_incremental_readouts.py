"""Fit the unchanged readouts as complete CPU representations become available."""
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from build_raw_cache import ROOT, save_json, sha256
from audit_training_records import validate_history
from readouts import fit_readouts
from run_main_fits_cpu import descriptors


def now():
    return datetime.now(timezone.utc).isoformat()


def planned_jobs(selections, seeds):
    jobs = []
    for fold, seed, condition, wi, width, relu in descriptors(selections, seeds):
        name = f'f{fold}_s{seed}_d{width}_{condition}_{"relu" if relu else "linear"}'
        jobs.append({'name': name, 'fold': fold, 'seed': seed,
                     'source_run': f'results/main_fits_v1/{name}'})
    for fold in range(3):
        for seed in seeds:
            jobs.append({'name': f'input_f{fold}_s{seed}', 'fold': fold,
                         'seed': seed, 'source_run': 'input'})
    return jobs


def main():
    assert Path.cwd().resolve() == ROOT and ROOT.stat().st_uid == os.getuid()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '1'
    assert json.loads((ROOT/'manifests/gpu1_approval.json').read_text())['user_approved_device'] == 1
    os.umask(0o077)
    ledger = ROOT/'results/incremental_readouts_v1'
    ledger.mkdir(exist_ok=False)
    state_path = ROOT/'manifests/incremental_readouts_state.json'
    assert not state_path.exists()
    state = {'status': 'waiting_for_unoccupied_GPU_1', 'started_utc': now(),
             'completed': 0, 'planned': 150, 'device': 1, 'scope': str(ROOT)}
    save_json(state_path, state)
    paths = ['scripts/readouts.py', 'scripts/study_core.py', 'scripts/run_incremental_readouts.py',
             'scripts/audit_training_records.py', 'docs/ANALYSIS_SPEC.md',
             'docs/INCREMENTAL_READOUT_EXECUTION.md', 'configs/TRAINING_LOCK.json',
             'results/main_fits_v1/lock.json', 'manifests/gpu1_approval.json']
    lock = {p: sha256(ROOT/p) for p in paths}
    save_json(ledger/'lock.json', lock)

    def check_sources():
        for relative, digest in lock.items():
            assert sha256(ROOT/relative) == digest, relative

    try:
        deadline, free_count = time.monotonic()+8*3600, 0
        while True:
            check_sources()
            used = float(subprocess.check_output(['nvidia-smi', '--id=1',
                '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
            apps = subprocess.check_output(['nvidia-smi', '--id=1',
                '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
            free_count = free_count+1 if used <= 512 and not apps else 0
            state.update(last_check_utc=now(), gpu_memory_used_mib=used,
                         gpu_has_compute_processes=bool(apps))
            save_json(state_path, state)
            if free_count >= 2:
                break
            if time.monotonic() > deadline:
                raise RuntimeError('GPU 1 wait exceeded eight hours; no sharing attempted')
            time.sleep(30)
        assert torch.cuda.device_count() == 1
        main_lock = json.loads((ROOT/'results/main_fits_v1/lock.json').read_text())
        config = json.loads((ROOT/'configs/TRAINING_LOCK.json').read_text())
        selections = json.loads((ROOT/'results/width_selection_v1/SUMMARY.json').read_text())
        jobs = planned_jobs(selections, config['main_seeds'])
        assert len(jobs) == len({j['name'] for j in jobs}) == 150
        obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
        labels = (obs.AuthorCellType == 'cDC2').to_numpy()
        related = obs.AuthorCellType.isin(['cDC2', 'Pre-cDC']).to_numpy()
        out = ROOT/'results/readouts_v1'
        out.mkdir(exist_ok=False)
        records, cache = {}, {}
        started = time.monotonic()
        while len(records) < len(jobs):
            check_sources()
            if time.monotonic()-started > 12*3600:
                raise RuntimeError('Incremental readout wall cap reached; preserve partial files')
            ready = [job for job in jobs if job['name'] not in records and
                     (job['source_run'] == 'input' or
                      (ROOT/job['source_run']/'result.json').exists())]
            if not ready:
                state.update(status='waiting_for_next_completed_CPU_model', last_check_utc=now())
                save_json(state_path, state)
                time.sleep(15)
                continue
            job = ready[0]
            fold, seed = job['fold'], job['seed']
            if cache.get('fold') != fold:
                folder = ROOT/f'data/processed/fold_{fold}'
                cache = {'fold': fold, 'matrix': sparse.load_npz(folder/'expression_log1p.npz'),
                         'parts': np.load(folder/'partitions.npz')}
            matrix, parts = cache['matrix'], cache['parts']
            representation_digest = None
            if job['source_run'] == 'input':
                features = matrix.toarray()
            else:
                source = ROOT/job['source_run']
                fitted = json.loads((source/'config.json').read_text())
                result = json.loads((source/'result.json').read_text())
                assert fitted['metadata']['main_lock'] == main_lock
                assert fitted['device'] == 'cpu'
                assert result['config_sha256'] == sha256(source/'config.json')
                representation_digest = sha256(source/'selected.npz')
                assert result['selected_sha256'] == representation_digest
                history = [json.loads(line) for line in (source/'history.jsonl').read_text().splitlines()]
                validate_history(fitted, result, history)
                W = np.load(source/'selected.npz')['W']
                features = np.asarray(matrix@W.T, dtype=np.float32)
            state.update(status='fitting_readout', current=job['name'], last_check_utc=now())
            save_json(state_path, state)
            destination = out/job['name']
            tick = time.monotonic()
            fit_readouts(features, labels, parts['probe'], parts['validation'], related, seed, destination)
            record = dict(job, readout_folder=str(destination.relative_to(ROOT)),
                selected_representation_sha256=representation_digest,
                scores_sha256=sha256(destination/'scores.npz'),
                selection_sha256=sha256(destination/'selection.json'),
                seconds=time.monotonic()-tick)
            records[job['name']] = record
            save_json(ledger/'progress.json', {'complete': len(records), 'planned':150,
                                             'records': list(records.values())})
            state.update(completed=len(records), last_completed=job['name'], last_check_utc=now())
            save_json(state_path, state)
            print(json.dumps({'readouts_complete': len(records), 'name': job['name'],
                              'seconds': record['seconds']}), flush=True)
            del features
        save_json(ledger/'SUMMARY.json', {'status': 'complete', 'records': [records[j['name']] for j in jobs],
            'lock': lock, 'seconds': time.monotonic()-started, 'device': 1,
            'scope': 'training/validation selection only; canonical summary and held-out scoring follow'})
        state.update(status='complete', finished_utc=now())
        save_json(state_path, state)
    except BaseException as error:
        state.update(status='requires_review', error=str(error), stopped_utc=now())
        save_json(state_path, state)
        raise


if __name__ == '__main__':
    main()
