# Separate check of the counts in 6_published_definitions.py with scikit-learn's r2_score, LinearRegression and PCA, for one network per fold. Output in printed/independent_check.txt
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='2'
import numpy as np
from scipy import sparse
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.decomposition import PCA
for f,s,arm in [(0,10000,'high'),(1,10017,'low'),(2,10033,'weighted')]:
    X=sparse.load_npz(f'data/processed/fold_{f}/expression_log1p.npz').tocsr(); parts=np.load(f'data/processed/fold_{f}/partitions.npz'); te,tr=parts['test'],parts['train']; assert not set(te)&set(tr)
    z=np.load(f'primary_resolution_2026-11-15/fits/f{f}_s{s}_d8_{arm}_relu/selected.npz'); W,b=z['W'].astype(float),z['b'].astype(float); rows=np.load(f'primary_resolution_2026-11-15/samples/f{f}_s{s}.npz')[arm]; assert not set(rows)&set(te)
    E=X[np.sort(np.random.default_rng(5+f).permutation(te)[:6000])].toarray().astype(float); E2=X[np.sort(np.random.default_rng(999+f).permutation(te)[:6000])].toarray().astype(float); T=X[rows].toarray().astype(float)
    for name,Y in [('same test cells as the main run',E),('other test cells',E2)]:
        own=r2_score(Y,np.maximum(Y@W.T@W+b,0),multioutput='raw_values'); lin=r2_score(Y,LinearRegression().fit(T@W.T,T).predict(Y@W.T),multioutput='raw_values'); best=r2_score(Y,LinearRegression().fit(Y@W.T,Y).predict(Y@W.T),multioutput='raw_values'); const=Y.std(0)<1e-9
        rec=((own>=.5)|(lin>=.5))&~const; non=(own>=.5)&(lin<.5)&(best<.5)&~const; print(f,s,arm,name,'| recovered',rec.sum(),'linear',((lin>=.5)&~const).sum(),'only nonlinear',non.sum(),flush=True)
    p=PCA(8,svd_solver='full').fit(T); q=r2_score(E,p.inverse_transform(p.transform(E)),multioutput='raw_values'); print('      PCA from scikit-learn recovers',int(((q>=.5)&(E.std(0)>1e-9)).sum()),flush=True)
