# Read-only: does a two-Gaussian model turn code separation (validation donors) and test prevalence into the observed test AP? Uses saved outputs only.
import json, sys, numpy as np
from scipy.stats import norm, spearmanr
rows = json.loads([l for l in open(sys.argv[1]) if l.startswith('JSON')][0][5:])
def ap_binormal(d, q):
    t = np.linspace(-8, 8 + d, 4001); tpr = 1 - norm.cdf(t - d); fpr = 1 - norm.cdf(t)
    prec = q * tpr / np.maximum(q * tpr + (1 - q) * fpr, 1e-300)
    o = np.argsort(tpr); return float(np.trapz(prec[o], tpr[o]))
import collections
# test prevalence is not in the pilot rows: report AP predicted at a range of prevalences against observed means
for target in ['gdT', 'MAIT']:
    R = [r for r in rows if r['target'] == target]
    print(target)
    for c in ['C', 'A', 'B', 'E', 'CW', 'AW']:
        q = [r for r in R if r['cond'] == c]
        d_un, d_val, d_in = [np.mean([r[k] for r in q]) for k in ('dp_un', 'dp_val', 'dp_in')]
        print('  %-3s d-prime validation %.2f -> AP at prevalence 3%% %.3f, 5%% %.3f, 8%% %.3f | from fitted cells %.2f -> AP at 5%% %.3f | observed %.3f' % (
            c, d_val, ap_binormal(d_val, .03), ap_binormal(d_val, .05), ap_binormal(d_val, .08), d_in, ap_binormal(d_in, .05), np.mean([r['ap'] for r in q])))
print('required separation for precision 0.8 at recall 0.8: prevalence 5%% %.2f, 1%% %.2f, 0.5%% %.2f, 0.1%% %.2f' % tuple(norm.ppf(.8) + norm.ppf(1 - q * .8 * .2 / ((1 - q) * .8)) for q in [.05, .01, .005, .001]))
