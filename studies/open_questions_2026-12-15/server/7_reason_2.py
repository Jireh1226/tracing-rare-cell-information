# Question 7, exploratory: how far apart are gdT cells and all other test T cells along the classifier's own direction, and how spread out are the others?
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='4'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import json, numpy as np, torch
from pathlib import Path
from scipy import sparse
root=Path('reproduction_20261118/output/hao'); meta=dict(np.load(root/'metadata.npz')); X=sparse.load_npz(root/'log_tcells.npz').tocsr(); ci={c:i for i,c in enumerate(meta['cell_id'])}; gi={g:i for i,g in enumerate(meta['gene_id'])}; lab,don=meta['celltype.l2'],meta['donor']; out=[]
for f in range(4):
    folder=root/'rarity_mechanism'/f'fold{f}'; split=dict(np.load(folder/'split.npz')); genes=np.array([gi[g] for g in split['genes']]); ids=dict(np.load(root/'cell_tracking'/f'fold{f}'/'identities.npz')); te=np.array([ci[c] for c in split['test_cells']]); x=X[te][:,genes].astype(float); y=lab[te]=='gdT'; d=don[te]
    for s in range(3):
        for a in ['high','low','weighted']:
            W=torch.load(folder/f'relu_{s}_{a}'/'selected.pt',weights_only=True,map_location='cpu')['W'].numpy().astype(float); z=np.asarray(x@W.T); sc=np.load(folder/f'relu_{s}_{a}'/'scale.npz'); md=np.load(folder/f'relu_{s}_{a}'/'model_gdT_logistic.npz'); v=np.zeros(50); v[sc['variable']]=md['coef'].ravel()/sc['scale']; t=z@v; st=np.zeros(y.sum())
            for w in np.unique(d): m=d==w; st[d[y]==w]=(t[m&y]-t[m&~y].mean())/t[m&~y].std()
            out.append(dict(fold=f,seed=s,arm=a,standardized=st.tolist(),gap=float(np.mean([t[(d==w)&y].mean()-t[(d==w)&~y].mean() for w in np.unique(d)])),spread=float(np.mean([t[(d==w)&~y].std() for w in np.unique(d)]))))
json.dump(out,sys.stdout)
