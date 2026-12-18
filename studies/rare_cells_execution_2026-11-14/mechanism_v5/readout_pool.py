"""Label/row-provenance audit and deterministic nested readout pools; no expression read."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_channels import model_entries
from common import guard, digest, save, now


def balanced_order(candidates, donors, initial, rng):
    """Add without replacement to the least-represented available donor."""
    groups = sorted(set(donors[candidates]) | set(donors[initial]))
    bins = {g: list(rng.permutation(candidates[donors[candidates] == g])) for g in groups}
    counts = {g: int(np.sum(donors[initial] == g)) for g in groups}
    result = []
    while any(bins.values()):
        group = min((g for g in groups if bins[g]), key=lambda g: (counts[g], g))
        result.append(bins[group].pop())
        counts[group] += 1
    return np.array(result, dtype=int)


def run(root):
    out = HERE / 'readout_pool'
    out.mkdir(exist_ok=True)
    assert not (out / 'SUMMARY.json').exists(), 'Preserve original pool audit'
    models = model_entries(root)
    obs_path = root / 'data/raw/hca_observations.csv.gz'
    obs = pd.read_csv(obs_path, index_col=0, low_memory=False)
    labels, donors = obs.AuthorCellType.to_numpy(), obs.donor_id.to_numpy()
    hashes = {str(obs_path.relative_to(root)): digest(obs_path),
              str(Path(__file__).relative_to(root)): digest(__file__)}
    reports = []
    for fold in range(3):
        folder = root / f'data/processed/fold_{fold}'
        part = np.load(folder / 'partitions.npz')
        meta = json.loads((folder / 'manifest.json').read_text())
        original = part['probe'][labels[part['probe']] == 'cDC2']
        assert len(original) == 100
        union = []
        provenance = []
        for item in [m for m in models if m['fold'] == fold]:
            sample_path = folder / f"samples_seed_{item['seed']}.npz"
            samples = np.load(sample_path)
            np.testing.assert_array_equal(samples['weighted'], samples['low'])
            assert item['condition'] in ['low', 'weighted', 'm0_c0', 'm1_c0', 'm0_c1', 'm1_c1']
            rows = samples['low']
            assert len(rows) == 20000 and np.sum(labels[rows] == 'cDC2') == 100
            # Each assayed encoder descends from this recorded low/weighted fit.
            if item['encoder'] == 'factorial':
                config_path = (root / item['checkpoint']).parent / 'START.json'
            else:
                kind = 'linear' if item['encoder'] == 'pca' else 'relu'
                config_path = root / f"results/main_fits_v1/f{fold}_s{item['seed']}_d8_{item['condition']}_{kind}/config.json"
            config = json.loads(config_path.read_text())
            assert config['metadata']['sample_sha256'] == digest(sample_path)
            hashes[str(config_path.relative_to(root))] = digest(config_path)
            hashes[str(sample_path.relative_to(root))] = digest(sample_path)
            union.extend(rows.tolist())
            provenance.append(dict(checkpoint=item['checkpoint'], sample=str(sample_path.relative_to(root)),
                                   config=str(config_path.relative_to(root)), rows='low=weighted'))
        union = np.unique(union)
        forbidden = np.unique(np.r_[union, part['validation'], part['test'], part['probe']])
        candidate = part['train'][(labels[part['train']] == 'cDC2') & ~np.isin(part['train'], forbidden)]
        assert not np.isin(original, np.r_[union, part['validation'], part['test']]).any()
        assert set(donors[np.r_[original, candidate]]) <= set(meta['train_donors'])
        added = balanced_order(candidate, donors, original, np.random.default_rng(78131 + fold))
        ordered = np.r_[original, added]
        sizes = [n for n in [100, 250, 500] if len(ordered) >= n]
        arrays = dict(original=original, eligible_extra=candidate, excluded_fit_rows=union)
        for n in sizes:
            arrays[f'n{n}'] = ordered[:n]
        # Training-only control for an unusually difficult original 100-cell set.
        for repeat in range(3):
            control = balanced_order(np.r_[original, candidate], donors, np.array([], dtype=int),
                                     np.random.default_rng(61201 + fold * 10 + repeat))[:100]
            assert len(control) == 100
            arrays[f'control100_r{repeat}'] = control
        np.savez_compressed(out / f'fold_{fold}.npz', **arrays)
        counts = lambda rows: {str(g): int(np.sum(donors[rows] == g)) for g in meta['train_donors']}
        reports.append(dict(fold=fold, original_counts=counts(original), extra_counts=counts(candidate),
                            fit_union_target_count=int(np.sum(labels[union] == 'cDC2')),
                            total_available=len(ordered), sizes=sizes,
                            selected_counts={k: counts(v) for k, v in arrays.items() if k.startswith(('n', 'control'))},
                            encoders=len(provenance), provenance=provenance))
        for name in ['partitions.npz', 'manifest.json']:
            hashes[str((folder/name).relative_to(root))] = digest(folder/name)
    assert all(digest(root / p) == h for p, h in hashes.items())
    result = dict(utc=now(), status='complete', expression_read=False, folds=reports,
                  all_sizes_feasible=all(r['sizes'] == [100, 250, 500] for r in reports),
                  exposure='Additional cells excluded from every included AE/PCA fit; preprocessing/marker-selection exposure remains.',
                  input_hashes=hashes, output_hashes={f'fold_{f}.npz': digest(out/f'fold_{f}.npz') for f in range(3)})
    save(out / 'SUMMARY.json', result)
    print(json.dumps({k: result[k] for k in ['status', 'expression_read', 'all_sizes_feasible']}))
    for r in reports:
        print(json.dumps({k: r[k] for k in ['fold', 'total_available', 'extra_counts', 'selected_counts']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True)
    run(guard(p.parse_args().root))
