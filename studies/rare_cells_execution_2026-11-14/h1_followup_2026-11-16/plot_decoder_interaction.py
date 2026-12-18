"""Plot the audited, archived geometry and prediction rarity contrasts."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE/'decoder_interaction'
os.environ['MPLCONFIGDIR'] = str(OUT/'plot_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

result = json.loads((OUT/'RESULTS.json').read_text())
audit = json.loads((OUT/'INDEPENDENT_AUDIT.json').read_text())
assert result['status'] == 'complete' and audit['status'] == 'PASS'
rows = result['summaries']
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, kind, mode, metric, title, xlabel in [
    (axes[0], 'geometry', 'na', 'D', 'Marker geometry', 'Change in marker dimensionality A'),
    (axes[1], 'function', 'full', 'mse', 'Held-out marker prediction', 'Change in expression MSE (lower is better)')]:
    ax.axvline(0, color='.6', linewidth=1)
    for y, model, color in [(1, 'linear', '#444444'), (0, 'relu', '#28689B')]:
        r = next(x for x in rows if x['kind'] == kind and x['mode'] == mode
                 and x['metric'] == metric and x['quantity'] == model+'_low_minus_high')
        ax.scatter(r['values'], [y]*5, color=color, s=13, alpha=.4, zorder=2)
        ax.errorbar(r['mean'], y, xerr=[[r['mean']-r['lower']], [r['upper']-r['mean']]],
                    fmt='o', color=color, capsize=4, markersize=6, linewidth=1.5, zorder=3)
    ax.set_yticks([1, 0], ['Linear-output AE', 'ReLU-output AE'])
    ax.set_ylim(-.6, 1.6)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.tick_params(labelsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', alpha=.15)
fig.suptitle('Response to reducing cDC2 training share from 5% to 0.5%', fontsize=12)
fig.text(.5, .025, 'Saved epoch-400 models; five paired seeds and exploratory 95% intervals.\n'
         'Prediction uses the same 100-cell affine readout budget and held-out donors.',
         ha='center', fontsize=8)
fig.tight_layout(rect=[0, .12, 1, .91])
path = OUT/'geometry_and_prediction.png'
assert not path.exists(), 'Preserve prior figure'
fig.savefig(path, dpi=160)
plt.close(fig)
print(path)
