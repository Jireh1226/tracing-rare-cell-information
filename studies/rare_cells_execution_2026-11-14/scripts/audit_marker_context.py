"""Describe the fixed training-selected panels using two cell-cycle gene sets.

No expression/model fitting, panel changes, outcome comparisons or enrichment
tests. Only small public annotation JSON files are downloaded, never code.
"""
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from build_raw_cache import ROOT, save_json, sha256


SETS = ['HALLMARK_G2M_CHECKPOINT', 'HALLMARK_E2F_TARGETS']
BASE = 'https://www.gsea-msigdb.org/gsea/msigdb/human/'


def memberships(row, annotations):
    # The CELLxGENE table has both the original and updated feature symbol.
    # Compare either exact symbol; do not guess aliases or count a gene twice.
    names = {str(row[key]) for key in ['gene_symbols', 'feature_name'] if pd.notna(row[key])}
    return {name: bool(names & genes) for name, genes in annotations.items()}


def main():
    assert Path.cwd().resolve() == ROOT
    destination = ROOT/'results/marker_context_v1'
    destination.mkdir(exist_ok=False)
    annotation_folder = ROOT/'data/annotations/msigdb_cell_cycle_20261114'
    annotation_folder.mkdir(parents=True, exist_ok=False)
    source_records, annotations = [], {}
    for name in SETS:
        url = BASE+f'download_geneset.jsp?fileType=json&geneSetName={name}'
        with urllib.request.urlopen(url, timeout=30) as response:
            assert response.geturl().startswith(BASE)
            body = response.read(128*1024+1)
            assert len(body) <= 128*1024
        value = json.loads(body)
        assert set(value) == {name} and value[name]['pmid'] == '26771021'
        symbols = value[name]['geneSymbols']
        assert len(symbols) == len(set(symbols)) == 200
        path = annotation_folder/f'{name}.json'
        path.write_bytes(body)
        annotations[name] = set(symbols)
        source_records.append({'name': name, 'url': url, 'bytes': len(body),
            'sha256': sha256(path), 'gene_count': len(symbols),
            'systematic_name': value[name]['systematicName'], 'pmid': value[name]['pmid']})
    input_hashes, rows, summaries = {}, [], []
    for fold in range(3):
        folder = ROOT/f'data/processed/fold_{fold}'
        genes = pd.read_csv(folder/'genes.csv', index_col=0)
        metadata = json.loads((folder/'manifest.json').read_text())
        for path in [folder/'genes.csv', folder/'manifest.json']:
            input_hashes[str(path.relative_to(ROOT))] = sha256(path)
        for panel, indices in metadata['panel_local'].items():
            panel_rows = []
            for rank, index in enumerate(indices):
                gene = genes.iloc[index]
                flags = memberships(gene, annotations)
                row = {'fold': fold, 'panel': panel, 'rank': rank+1, 'gene_id': genes.index[index],
                    'original_symbol': gene.gene_symbols, 'feature_name': gene.feature_name,
                    **flags, 'in_either_reference_set': any(flags.values())}
                panel_rows.append(row)
                rows.append(row)
            summaries.append({'fold': fold, 'panel': panel, 'n_markers': len(panel_rows),
                'counts': {key: sum(r[key] for r in panel_rows)
                           for key in [*SETS, 'in_either_reference_set']},
                'matched_original_symbols': [r['original_symbol'] for r in panel_rows
                                             if r['in_either_reference_set']]})
    for relative, digest in input_hashes.items():
        assert sha256(ROOT/relative) == digest
    pd.DataFrame(rows).to_csv(destination/'marker_annotations.csv', index=False)
    report = {'status': 'complete', 'utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Descriptive marker context; no enrichment p-values, model outcomes or panel changes.',
        'timing': 'Reference sets chosen after inspecting training marker names and before H1/H2 outcomes.',
        'matching': 'Exact original or updated CELLxGENE symbol; no inferred alias mapping.',
        'limits': 'Membership is not a cell-cycle phase or causal test. Nonmembership does not exclude cell-cycle effects.',
        'sources': source_records, 'inputs_unchanged': input_hashes, 'panels': summaries,
        'script_sha256': sha256(Path(__file__))}
    save_json(destination/'SUMMARY.json', report)
    print(json.dumps({'marker_context_complete': True, 'panels': summaries}), flush=True)


if __name__ == '__main__':
    main()
