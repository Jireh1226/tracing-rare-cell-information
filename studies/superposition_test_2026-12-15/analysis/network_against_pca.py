"""Does the marrow network also lose less than PCA, donor by donor? Both cohorts, same five seeds. Signed-ranks test (Demsar 2006). Recorded only; the rule compares with the linear-output network."""
from pathlib import Path
import json
import numpy as np
from scipy import stats
project = Path(__file__).resolve().parents[2]; arms = ['high', 'low']
m = json.loads((project / 'superposition_test_2026-12-15/results/marrow.json').read_text()); of = dict(relu=lambda r: r['model'] == 'original' and r['checkpoint'] == 'checkpoint_0100.npz', linear=lambda r: r['model'] == 'linear_output', pca=lambda r: r['model'] == 'pca'); first = {}
for k, q in of.items(): R = {(r['fold'], r['seed'], r['arm']): r['ap_activations'] for r in m if q(r)}; seeds = sorted({x[1] for x in R}); V = np.array([[np.concatenate([R[f, s, a] for f in range(3)]) for a in arms] for s in seeds]); first[k] = (V[:, 1] - V[:, 0]).mean(0)
J = {(r['model'], r['fold'], r['seed'], r['arm']): r for r in json.loads((project / 'open_questions_2026-12-15/results/cohort.json').read_text()) if 'arm' in r}; L = {(x['fold'], x['seed'], x['arm']): x['judge'] for x in json.loads((project / 'open_questions_2026-12-15/results/cohort_published.json').read_text()) if x['model'] == 'linear_output'}; seeds = sorted({k[1] for k in L}); second = {}
for k, g in dict(relu=lambda f, s, a: J['network', f, s, a], linear=lambda f, s, a: L[f, s, a], pca=lambda f, s, a: J['pca', f, s, a]).items(): V = np.array([[np.concatenate([[v['ap'] for v in g(f, s, a)['donors']] for f in range(4)]) for a in arms] for s in seeds]); second[k] = (V[:, 1] - V[:, 0]).mean(0)
for name, F in [('first cohort', first), ('second cohort', second)]:
    for k in ['linear', 'pca']: g = F['relu'] - F[k]; print(f"{name}: network against {'the linear-output network' if k == 'linear' else 'PCA'}: loses less by {g.mean():+.3f}, in {(g > 0).sum()} of {len(g)} donors, p = {stats.wilcoxon(g).pvalue:.3f}, by donor {np.round(g, 3).tolist()}")
