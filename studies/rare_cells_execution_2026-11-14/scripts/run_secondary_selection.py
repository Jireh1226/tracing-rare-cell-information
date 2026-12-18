"""Validation-only secondary selection with a prospective resource gate."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from build_raw_cache import ROOT, save_json, sha256
from readouts import fit_readouts
from reencoding import fit_reencoder, fit_linear_grid


def sca_is_eligible(summary, validity, summary_path):
    """An integrity-complete fit is not evidence of numerical validity."""
    assert validity['status'] in {'validated', 'held_for_numerical_review'}
    if validity['status'] == 'held_for_numerical_review':
        return False
    assert validity['fit_summary_sha256'] == sha256(summary_path)
    return summary['status'] == 'complete'


def fit_bundle(features, labels, related, train, probe, validation, seed, width, folder):
    folder.mkdir(exist_ok=False)
    start = time.monotonic()
    arms = {}
    for arm, learned, sparse_code in [('sparse', True, True), ('dense', True, False),
                                      ('random_sparse', False, True), ('random_dense', False, False)]:
        candidates = [width//8, width//4, width//2] if sparse_code else [None]
        assert len(set(candidates)) == len(candidates)
        records, best, winner = [], -np.inf, None
        for active in candidates:
            name = f'{arm}_k{active}'
            code, fit = fit_reencoder(features, train, validation, seed, active, folder/name,
                                     learned=learned)
            C = [.01, 1., 100.] if sparse_code else np.logspace(-4, 4, 9)
            scores, selected = fit_linear_grid(code, labels, probe, validation, related,
                                              C, folder/f'{name}_classifier')
            candidate = {'active': active, 'fit_folder': name,
                         'classifier_folder': f'{name}_classifier',
                         'best_validation_AP': selected['selected']['validation_related_ap'],
                         'C': selected['selected']['C'], 'fit_seconds': fit['seconds']}
            records.append(candidate)
            if candidate['best_validation_AP'] > best:
                best, winner, chosen = candidate['best_validation_AP'], scores.copy(), candidate
            del code, scores
        score_path = folder/f'{arm}_scores.npz'
        np.savez_compressed(score_path, scores=winner)
        arms[arm] = {'chosen': chosen, 'candidates': records,
                     'score_file': score_path.name, 'scores_sha256': sha256(score_path),
                     'validation_configurations': 9}
    result = {'arms': arms, 'seconds': time.monotonic()-start,
              'scope': 'no held-out outcomes scored'}
    save_json(folder/'selection.json', result)
    return result


def main():
    assert Path.cwd().resolve() == ROOT
    # A separate driver waits for the main pipeline. This assertion prevents
    # an accidental direct launch from sharing its device.
    state = json.loads((ROOT/'manifests/pipeline_state.json').read_text())
    assert state['status'] == 'core_complete_pending_review'
    main_path = ROOT/'results/main_fits_v1/SUMMARY.json'
    main_fits = json.loads(main_path.read_text())
    assert main_fits['status'] == 'complete'
    sca_path = ROOT/'results/sca_fits_v1/SUMMARY.json'
    sca = json.loads(sca_path.read_text()) if sca_path.exists() else {'status': 'unavailable'}
    validity_path = ROOT/'manifests/sca_numerical_status.json'
    validity = json.loads(validity_path.read_text())
    sca_validated = sca_is_eligible(sca, validity, sca_path)
    out = ROOT/'results/secondary_selection_v1'
    out.mkdir(exist_ok=False)
    lock = {p: sha256(ROOT/p) for p in ['scripts/reencoding.py', 'scripts/readouts.py',
        'scripts/run_secondary_selection.py', 'docs/SECONDARY_SPEC.md']}
    lock['main_fits_sha256'] = sha256(main_path)
    lock['manifests/sca_numerical_status.json'] = sha256(validity_path)
    save_json(out/'lock.json', lock)
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    target = (obs.AuthorCellType == 'cDC2').to_numpy()
    related = obs.AuthorCellType.isin(['cDC2', 'Pre-cDC']).to_numpy()
    all_fits = [r for r in main_fits['fits'] if r['model'] == 'relu' and r['condition'] in {'high', 'low'}]
    assert len(all_fits) == 60
    trial = [r for r in all_fits if r['fold'] == 0 and r['seed'] == 0 and r['condition'] == 'low']
    assert len(trial) == 2
    ordered = trial + [r for r in all_fits if r not in trial]
    records, sca_records, timings, sca_timings = [], [], [], []
    fold_cache = {}
    sca_lookup = {(r['fold'], r['seed'], r['condition'], r['width_role']): r
                  for r in sca.get('records', [])} if sca_validated else {}
    sca_enabled = bool(sca_lookup)
    gate_passed = False
    started = time.monotonic()
    for index, fit in enumerate(ordered):
        if time.monotonic()-started > 8*3600:
            raise RuntimeError('Secondary wall-time cap reached; preserve partial selections, no test scoring')
        for relative, digest in lock.items():
            if relative != 'main_fits_sha256':
                assert sha256(ROOT/relative) == digest
        fold = fit['fold']
        if fold not in fold_cache:
            folder = ROOT/f'data/processed/fold_{fold}'
            fold_cache = {fold: (sparse.load_npz(folder/'expression_log1p.npz'),
                                  np.load(folder/'partitions.npz'))}
        matrix, parts = fold_cache[fold]
        sample = np.load(ROOT/f'data/processed/fold_{fold}/samples_seed_{fit["seed"]}.npz')
        source = ROOT/fit['run']/'selected.npz'
        assert sha256(source) == fit['selected_sha256']
        W = np.load(source)['W']
        features = np.asarray(matrix@W.T, dtype=np.float32)
        name = Path(fit['run']).name
        result = fit_bundle(features, target, related, sample[fit['condition']], parts['probe'],
                            parts['validation'], fit['seed'], fit['width'], out/name)
        records.append({'source_run': fit['run'], 'folder': str((out/name).relative_to(ROOT)),
                        'fold': fold, 'seed': fit['seed'], 'condition': fit['condition'],
                        'width': fit['width'], 'width_role': fit['width_role'],
                        'selection_sha256': sha256(out/name/'selection.json'), 'seconds': result['seconds']})
        if index < 2:
            timings.append(result['seconds'])
        if sca_enabled:
            sr = sca_lookup[(fold, fit['seed'], fit['condition'], fit['width_role'])]
            loading_path = ROOT/sr['folder']/'loadings.npz'
            assert sha256(loading_path) == sr['loadings_sha256']
            loading = np.load(loading_path)['loadings']
            sca_features = np.asarray(matrix@loading, dtype=np.float32)
            destination = out/f'{name}_sca_readout'
            tick = time.monotonic()
            # Reuse the tested routine; its additional linear reference is
            # retained descriptively, while the specified SCA readout is MLP.
            fit_readouts(sca_features, target, parts['probe'], parts['validation'], related,
                         fit['seed'], destination)
            seconds = time.monotonic()-tick
            sca_records.append({'source_run': sr['folder'], 'fold': fold, 'seed': fit['seed'],
                'condition': fit['condition'], 'width': fit['width'], 'width_role': fit['width_role'],
                'folder': str(destination.relative_to(ROOT)), 'seconds': seconds,
                'scores_sha256': sha256(destination/'scores.npz'),
                'selection_sha256': sha256(destination/'selection.json')})
            if index < 2:
                sca_timings.append(seconds)
        if index == 1:
            grid_estimate = 1.5*60*max(timings)
            sca_estimate = 1.5*60*max(sca_timings) if sca_timings else 0.
            gate = {'reencoding_seconds_estimate': grid_estimate,
                    'SCA_readout_seconds_estimate': sca_estimate,
                    'cap_seconds': 8*3600, 'test_outcomes_observed': False}
            if grid_estimate > 8*3600:
                gate['decision'] = 'omit_secondary_grid_uniformly'
                save_json(out/'timing_gate.json', gate)
                save_json(out/'SUMMARY.json', {'status': 'omitted_by_predeclared_resource_gate',
                    'timing_gate': gate, 'scope': 'no held-out secondary outcomes scored'})
                return
            if grid_estimate+sca_estimate > 8*3600:
                sca_enabled = False
                gate['decision'] = 'reencoding_only_SCA_readouts_deferred_uniformly'
            else:
                gate['decision'] = 'complete_all_available_secondary_comparisons'
            save_json(out/'timing_gate.json', gate)
            gate_passed = True
        save_json(out/'progress.json', {'completed_reencoding_bundles': len(records), 'planned': 60,
            'completed_SCA_readouts': len(sca_records), 'gate_passed': gate_passed,
            'elapsed_seconds': time.monotonic()-started})
        print(json.dumps({'secondary_bundle': len(records), 'run': name,
                          'elapsed_seconds': time.monotonic()-started}), flush=True)
    save_json(out/'SUMMARY.json', {'status': 'complete', 'records': records,
        'sca_records': sca_records if sca_enabled else [], 'sca_readouts_included': sca_enabled,
        'sca_numerical_status': validity,
        'wall_seconds': time.monotonic()-started, 'main_fits_sha256': sha256(main_path),
        'sca_fits_sha256': sha256(sca_path) if sca_path.exists() else None,
        'scope': 'all models selected without held-out outcomes', 'lock': lock})


if __name__ == '__main__':
    main()
