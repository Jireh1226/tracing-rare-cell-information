"""Second look at 'does superposition cause the loss', from the project's first marrow run (14 November, seeds 0 to 4, the recipe later used for the forty-seed study; not the report's five-seed study). Reads rare_cells_execution_2026-11-14/analysis_v1/RESULTS.json and changes nothing.
Same network with ReLU or linear output at 8 dimensions, and with ReLU output at 128. AP for cDC2 against all marrow cells. Signed-ranks test over donors (Demsar 2006), two one-sided tests (Lakens 2017)."""
from pathlib import Path
import json
import numpy as np
from scipy import stats
project = Path(__file__).resolve().parents[2]; R = json.loads((project / 'rare_cells_execution_2026-11-14' / 'analysis_v1' / 'RESULTS.json').read_text())['records']; arms = ['high', 'low', 'weighted']; seeds = sorted({r['seed'] for r in R}); donors = sorted({n for r in R for n in r['donors']})
def ci(v, c=.95): v = np.asarray(v, float); h = stats.t.ppf((1 + c) / 2, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return v.mean(), v.mean() - h, v.mean() + h
fmt = lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'
for family in ['linear', 'mlp']:
    print(f"\n{'logistic regression' if family == 'linear' else 'neural-network classifier'}: AP at 5%, 0.5%, 0.5% weighted, {len(donors)} donors weighted equally, {len(seeds)} seeds"); T = {}
    for width, model, name in [(8, 'relu', 'ReLU output, 8 dimensions'), (8, 'linear', 'linear output, 8 dimensions'), (128, 'relu', 'ReLU output, 128 dimensions')]:
        V = {(n, r['seed'], r['condition']): d['identification'][family]['all_cell_AP'] for r in R if (r['width'], r['model']) == (width, model) for n, d in r['donors'].items()}; X = np.array([[[V[n, s, a] for a in arms] for s in seeds] for n in donors]); T[width, model] = X; fall, back = X[:, :, 1] - X[:, :, 0], X[:, :, 2] - X[:, :, 1]; w = stats.wilcoxon(fall.mean(1))
        print(f"   {name:29s}{np.round(X.mean((0, 1)), 3).tolist()} | rarity {fmt(ci(fall.mean(0)))}, down in {(fall.mean(1) < 0).sum()} of {len(donors)} donors, p = {w.pvalue:.3f} | weighting {fmt(ci(back.mean(0)))}")
    fall = {k: (X[:, :, 1] - X[:, :, 0]) for k, X in T.items()}
    for a, b, what in [((8, 'relu'), (8, 'linear'), 'ReLU loses less than linear by'), ((128, 'relu'), (8, 'relu'), '128 dimensions lose less than 8 by')]: g = fall[a] - fall[b]; print(f'   {what} {fmt(ci(g.mean(0)))}, in {(g.mean(1) > 0).sum()} of {len(donors)} donors, p = {stats.wilcoxon(g.mean(1)).pvalue:.3f}')
    e = ci(fall[128, 'relu'].mean(0), .90); bound = abs(fall[8, 'relu'].mean()) / 2; print(f'   no loss at 128 dimensions, bounds at half the loss at 8 (+/-{bound:.3f}): 90% interval [{e[1]:+.3f}, {e[2]:+.3f}]', 'inside: shown' if abs(e[1]) < bound and abs(e[2]) < bound else 'not inside')
