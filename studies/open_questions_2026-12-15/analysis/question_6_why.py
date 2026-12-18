"""Why the report's neural-network classifier showed no gain. Exploratory: run after question_6.py had given its answer. Reads classifier.json and report_classifier.json (the report's saved fitting records)."""
from pathlib import Path
import json, collections
import numpy as np
here = Path(__file__).resolve().parents[1] / 'results'; d = json.loads((here / 'classifier.json').read_text()); old = {(r['fold'], r['seed'], r['arm']): r for r in json.loads((here / 'report_classifier.json').read_text())}; arms = ['high', 'low', 'weighted']
best = {(r['fold'], r['seed'], r['arm']): min(r['settings'], key=lambda s: s['validation_loss']) for r in d}
print('report classifier: runs stopped by the 400-step limit:', sum(r['stopped_by_limit'] for r in old.values()), 'of', len(old)); print('retuned classifier: lower validation loss in', sum(best[k]['validation_loss'] < old[k]['validation_loss'] for k in best), 'of', len(best))
for a in arms: print(f'{a:9s} validation loss by fold, report -> retuned:', ', '.join(f"{np.mean([old[f, s, a]['validation_loss'] for s in range(3)]):.3f} -> {np.mean([best[f, s, a]['validation_loss'] for s in range(3)]):.3f}" for f in range(4)))
def table(pick):
    T = collections.defaultdict(list)
    for r in d:
        for v, a in zip(r['donors'], pick(r)): T[v, r['arm']].append(a)
    v = sorted({k[0] for k in T}); return v, np.array([[np.mean(T[q, a]) for a in arms] for q in v])
v, A = table(lambda r: r['saved']['MLP']); _, B = table(lambda r: min(r['settings'], key=lambda s: s['validation_loss'])['test'])
for q, x, y in zip(v, A, B): print(q, 'AP at 5%, 0.5%, 0.5% weighted | report', np.round(x, 3).tolist(), '| retuned', np.round(y, 3).tolist())
g = []
for i, s in enumerate(d[0]['settings']): t = table(lambda r: r['settings'][i]['test'])[1]; g.append((t[:, 2] - t[:, 1]).mean())
print(f'gain from weighting with one setting for all runs: above zero in {sum(q > 0 for q in g)} of {len(g)} settings, at least 0.05 in {sum(q >= .05 for q in g)}')
