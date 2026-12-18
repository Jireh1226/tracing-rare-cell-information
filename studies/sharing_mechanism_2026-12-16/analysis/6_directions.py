"""Does the latent space lose the distinct part of the cDC2 profile or gain in the shared part? Linear-encoder networks, both cohorts, test donors.
Intervals: paired t over seeds after averaging folds (the report's unit). Counts: fold-seed pairs."""
from common import *
D = load(HERE / 'results/c_directions.json'); SET = {(r['cohort'], r['fold']): r for r in D if r['model'] == 'setup'}; MONO = dict(HCA='CD14 Mono', GSE194122='CD14+ Mono')
def grab(cohort, model, f):
    R = {(r['fold'], r['seed'], r['arm']): r for r in D if r['cohort'] == cohort and r['model'] == model}; folds = sorted({k[0] for k in R}); seeds = sorted({k[1] for k in R}); return np.array([[[f(R[q, s, a]) for a in ARMS] for s in seeds] for q in folds], float)
def row(name, X, digits=3):
    t = f'{name:52s}' + ' '.join(f'{v:8.{digits}f}' for v in np.nanmean(X, (0, 1)))
    for lab, i, j in [('rarity', 1, 0), ('weighting', 2, 1)]: c = X[..., i] - X[..., j]; m, lo, hi = interval(c.mean(0)); t += f' | {lab} {m:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}] up {int((c > 0).sum())}/{c.size}'
    print(t)
if __name__ == '__main__':
    for (co, f), r in SET.items(): print(co, f, {k: {n: round(v['cosine'], 2) for n, v in r['gene'][k].items()} for k in r['gene']}, '| cell type nearest to cDC2:', r['nearest'].get('cDC2'))
    for co, models in [('HCA', ['study', 'relu100', 'linear100', 'pca']), ('GSE194122', ['study', 'linear_output', 'pca'])]:
        for mo in models:
            n = sum(r['cohort'] == co and r['model'] == mo for r in D); print(f'\n================ {co}, {mo}, {n} networks. Columns: 5%, 0.5%, 0.5% weighted')
            for cmp_ in ([MONO[co], 'Pre-cDC'] if co == 'HCA' else [MONO[co]]):
                print(f'-- cDC2 direction against {cmp_} (lengths in latent units)'); g = lambda k, w='test': (lambda r: r[w][cmp_][k])
                for k, lab in [('shared', 'shared part'), ('leak', 'distinct expression placed on the comparison direction'), ('distinct', 'distinct part'), ('cosine', 'cosine with the comparison direction'), ('kept_shared', 'share of comparison profile inside the latent space'), ('kept_distinct', 'share of distinct profile inside the latent space')]: row(lab, grab(co, mo, g(k)))
                row('distinct part, profiles from training donors', grab(co, mo, g('distinct', 'train')))
            print('-- what the decoder writes for the average test cell of each type (1 = fully reproduced)')
            for k, lab in [('cdc2_distinct', 'cDC2 cells, distinct part'), ('cdc2_shared', 'cDC2 cells, shared part'), ('mono_distinct', 'monocytes, cDC2-distinct part'), ('mono_shared', 'monocytes, shared part')]: row(lab, grab(co, mo, lambda r: r['output'][k]))
            print('-- identification, logistic regression, all marrow cells (mean over test donors)'); ap = lambda k, w='all': (lambda r: np.mean(r[k][w]))
            for k, lab in [('ap', 'z (as reported)'), ('ap_without_shared', 'z without the shared direction'), ('ap_without_distinct', 'z without the distinct direction'), ('ap_plus_shared', 'z plus the shared score'), ('ap_plus_distinct', 'z plus the distinct score'), ('ap_plus_control0', 'z plus a score for another cell type')]: row(lab, grab(co, mo, ap(k)))
            row('AP against monocytes only', grab(co, mo, ap('ap', 'mono'))); row('AP against all other cells', grab(co, mo, ap('ap', 'rest'))); row('squared Mahalanobis distance, cDC2 to monocytes', grab(co, mo, lambda r: r['d2_mono']), 2); row('  without the shared direction', grab(co, mo, lambda r: r['d2_mono_without_shared']), 2)
            print('-- where the classifier score of an average cDC2 cell comes from (in standard deviations of other cells)'); row('from the distinct part', grab(co, mo, lambda r: r['score']['from_distinct']), 2); row('from the shared part', grab(co, mo, lambda r: r['score']['from_shared']), 2); row('average monocyte score', grab(co, mo, lambda r: r['score']['mono']), 2)
            print('-- marker directions'); row('mean squared marker length', grab(co, mo, lambda r: r['markers']['length2'])); row('overlap (denominator of D)', grab(co, mo, lambda r: r['markers']['overlap'])); row('A', grab(co, mo, lambda r: r['markers']['A']), 5); row('total squared length of W', grab(co, mo, lambda r: r['scale']), 2)
