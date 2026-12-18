# Looking for the real reason behind question 7, after the fixed rule said no. Exploratory.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='4'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import json, numpy as np, torch
from pathlib import Path
from scipy import sparse
root=Path('reproduction_20261118/output/hao'); meta=dict(np.load(root/'metadata.npz')); X=sparse.load_npz(root/'log_tcells.npz').tocsr(); ci={c:i for i,c in enumerate(meta['cell_id'])}; gi={g:i for i,g in enumerate(meta['gene_id'])}; lab,don=meta['celltype.l2'],meta['donor']; out=[]
for f in range(4):
    folder=root/'rarity_mechanism'/f'fold{f}'; split=dict(np.load(folder/'split.npz')); genes=np.array([gi[g] for g in split['genes']]); ids=dict(np.load(root/'cell_tracking'/f'fold{f}'/'identities.npz')); ref=np.array([ci[c] for c in ids['reference_id']]); use=ids['query_label']=='gdT'; q=np.array([ci[c] for c in ids['query_id'][use]]); xq,xf=X[q][:,genes].astype(float),X[ref][:,genes].astype(float); types=np.unique(lab[ref]); o=int(np.flatnonzero(types=='gdT')[0]); marks=ids['gdT_markers']; rec_expr=xq[:,marks].toarray()
    R={a:[] for a in ['low','weighted']}
    for s in range(3):
        fitted=set(np.load(folder/f'sample_{s}_low.npz')['cell_id']); isfit=np.array([c in fitted for c in ids['reference_id']])
        for a in R:
            W=torch.load(folder/f'relu_{s}_{a}'/'selected.pt',weights_only=True,map_location='cpu')['W'].numpy().astype(float); zq,zf=np.asarray(xq@W.T),np.asarray(xf@W.T); C=np.array([zf[lab[ref]==t].mean(0) for t in types]); d2=((zq[:,None]-C[None])**2).sum(2); A=d2[:,o].copy(); d2[:,o]=np.inf; n=d2.argmin(1); B=d2[np.arange(len(q)),n]
            sc=np.load(folder/f'relu_{s}_{a}'/'scale.npz'); md=np.load(folder/f'relu_{s}_{a}'/'model_gdT_logistic.npz'); v=np.zeros(50); v[sc['variable']]=md['coef'].ravel()/sc['scale']; L=C[o]-C[n]; c2=(L**2).sum(1); g=lab[ref]=='gdT'
            Cn=np.array([zf[(lab[ref]==t)&~((lab[ref]=='gdT')&isfit)].mean(0) for t in types]); e2=((zq[:,None]-Cn[None])**2).sum(2); A2=e2[:,o].copy(); e2[:,o]=np.inf; B2=e2.min(1)
            p=np.load(folder/f'relu_{s}_{a}'/'predictions_gdT_logistic.npz'); score=p['p'].ravel(); rank=np.zeros(len(q))
            for w in np.unique(p['donor']): neg=np.sort(score[(p['donor']==w)&(p['y']==0)]); m=p['donor'][p['y']==1]==w; sx=score[(p['donor']==w)&(p['y']==1)]; rank[m]=(np.searchsorted(neg,sx,'left')+np.searchsorted(neg,sx,'right'))/(2*len(neg))
            R[a].append(dict(rank=rank,margin=(np.sqrt(B)-np.sqrt(A))/(np.sqrt(B)+np.sqrt(A)),margin_without_fitted=(np.sqrt(B2)-np.sqrt(A2))/(np.sqrt(B2)+np.sqrt(A2)),line=(B-A)/c2,classifier=2*((zq-C[n])@v)/(L@v)-1,cosine=(L@v)/np.sqrt(c2)/np.linalg.norm(v),center_gap=np.sqrt(c2),nearest=types[n],fitted_in_center=int((isfit&g).sum()),center_from_receptors=np.square((np.linalg.qr(W[:,marks])[0].T@L.T)).sum(0)/c2))
    for i in range(len(q)): out.append(dict(fold=f,receptor=rec_expr[i].tolist(),**{a:{k:[(str(r[k][i]) if k=='nearest' else float(r[k][i])) for r in R[a]] for k in R[a][0] if k!='fitted_in_center'} for a in R}))
    print('fold',f,'fitted gdT cells among the 200 that set the center',[r['fitted_in_center'] for r in R['low']],file=sys.stderr,flush=True)
json.dump(out,sys.stdout)
