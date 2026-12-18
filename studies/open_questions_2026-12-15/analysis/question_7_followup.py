"""Exploratory, decides nothing. The blood cells whose rank rose while their margin shrank: how far are they from the other T cells of their donor along the classifier's own direction?"""
from pathlib import Path
import json
import numpy as np
here = Path(__file__).resolve().parents[1]; R = json.loads((here / 'results' / 'margin_reason.json').read_text()); D = json.loads((here / 'results' / 'margin_reason_2.json').read_text()); get = lambda a, k: np.array([r[a][k] for r in R]); fold = np.array([r['fold'] for r in R])
rank = get('weighted', 'rank').mean(1) - get('low', 'rank').mean(1); margin = get('weighted', 'margin').mean(1) - get('low', 'margin').mean(1); S = (rank > 1e-12) & (margin < -1e-12)
Z = {a: np.concatenate([np.mean([r['standardized'] for r in D if r['fold'] == f and r['arm'] == a], 0) for f in range(4)]) for a in ['high', 'low', 'weighted']}; assert len(Z['low']) == len(R) and all((fold == f).sum() == len(next(r['standardized'] for r in D if r['fold'] == f)) for f in range(4))
print(f"{S.sum()} cells with a higher rank and a smaller margin under weighting | all {len(R)} gamma-delta test cells")
for name, m in [('these cells', S), ('all cells', np.ones(len(R), bool))]: print(f"   {name}: distance above the other T cells of the same donor along the classifier's direction, in their standard deviations: uniform {Z['low'][m].mean():.2f}, weighted {Z['weighted'][m].mean():.2f} | further away in {100 * (Z['weighted'][m] > Z['low'][m]).mean():.1f}% of cells")
