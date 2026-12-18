from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, numpy as np
from math import sqrt
J=json.load(open(ROOT/'results/jarvis_eval.json')); ARMS=['high','low','weighted']
print('=== A. What does cell rarity do to the marker genes? (training samples)')
for F in J['folds']:
    s=F['samples']; g=lambda a,k:np.array([x[k] for x in s if x['arm']==a])
    print(f"fold {F['fold']}: cDC2-panel detection rate in the 20,000 cells, mean over genes: 5% {g('high','p_on').mean():.3f} -> 0.5% {g('low','p_on').mean():.3f};  share of panel expression that comes from cDC2 cells {g('high','mass_share').mean():.3f} -> {g('low','mass_share').mean():.4f};  share of panel variance {g('high','var_share').mean():.3f} -> {g('low','var_share').mean():.4f};  precursors in sample {g('high','n_pre').mean():.0f} -> {g('low','n_pre').mean():.0f}")
    po=np.median(g('low','p_on')/g('high','p_on')); print('   median gene: detection ratio low/high',round(float(po),3),' range',np.round((g('low','p_on')/g('high','p_on')).mean(0).min(),3),np.round((g('low','p_on')/g('high','p_on')).mean(0).max(),3))
    print('   cDC2 panel:',' '.join(F['genes'][0])); print('   precursor panel:',' '.join(F['genes'][1]))
    print('   cell types with highest mean on the cDC2 panel:',F['types_cDC2'][:6]); print('   ... on the precursor panel:',F['types_Pre-cDC'][:7])
    print('   number of other cell types in which each cDC2 marker is higher than in cDC2:',F['n_types_gene_higher_cDC2']); print('   same for precursor markers:',F['n_types_gene_higher_Pre-cDC'])
P=[set(F['genes'][1]) for F in J['folds']]; C=[set(F['genes'][0]) for F in J['folds']]; print('cDC2 markers common to the three folds',len(C[0]&C[1]&C[2]),sorted(C[0]&C[1]&C[2])); print('precursor markers common',len(P[0]&P[1]&P[2]),sorted(P[0]&P[1]&P[2]))
