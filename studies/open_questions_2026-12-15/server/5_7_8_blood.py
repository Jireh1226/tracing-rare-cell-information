# Questions 5, 7 and 8. Saved blood models and predictions only, nothing is trained. Run from the project root on the server.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='4'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import json, numpy as np, torch
from pathlib import Path
from scipy import sparse
root=Path('reproduction_20261118/output/hao'); pred=Path('feedback_completion_2026-12-05/predictions'); out={}
meta=dict(np.load(root/'metadata.npz')); X=sparse.load_npz(root/'log_tcells.npz').tocsr(); ci={c:i for i,c in enumerate(meta['cell_id'])}; gi={g:i for i,g in enumerate(meta['gene_id'])}; lab,don=meta['celltype.l2'],meta['donor']
def weights(f,s,a): return torch.load(root/'rarity_mechanism'/f'fold{f}'/f'relu_{s}_{a}'/'selected.pt',weights_only=True,map_location='cpu')['W'].numpy().astype(float)
def kept(x,W,mu):
    "Share of each cell's squared distance from the training mean that lies in the encoder's row space."
    q=np.linalg.qr(W.T)[0]; p=np.asarray(x@q)-mu@q; return (p**2).sum(1)/(np.asarray(x.multiply(x).sum(1)).ravel()-2*np.asarray(x@mu).ravel()+mu@mu)
def positions(q,r,types,tl,own='gdT'):
    "Distance of each query cell from the gdT center, from the nearest other center, and between those two centers."
    C=np.array([r[tl==t].mean(0) for t in types]); d2=np.maximum((q**2).sum(1)[:,None]+(C**2).sum(1)[None]-2*q@C.T,0); o=int(np.flatnonzero(types==own)[0]); a=np.sqrt(d2[:,o]); d2[:,o]=np.inf; n=d2.argmin(1); return a,np.sqrt(d2[np.arange(len(q)),n]),((C[o]-C[n])**2).sum(1)
out['memorization']=[]; out['margins']=[]
for f in range(4):
    folder=root/'rarity_mechanism'/f'fold{f}'; split=dict(np.load(folder/'split.npz')); genes=np.array([gi[g] for g in split['genes']]); ids=dict(np.load(root/'cell_tracking'/f'fold{f}'/'identities.npz'))
    draws=[np.array([ci[c] for c in np.load(folder/f'sample_{s}_low.npz')['cell_id']]) for s in range(3)]; rare=np.unique(np.concatenate([d[lab[d]=='gdT'] for d in draws])); xr=X[rare][:,genes].astype(float).tocsr()
    inside=np.stack([np.isin(rare,d) for d in draws],1); keep={a:np.zeros((len(rare),3)) for a in ['low','weighted']}
    for s in range(3):
        mu=np.asarray(X[draws[s]][:,genes].astype(float).mean(0)).ravel()
        for a in keep: keep[a][:,s]=kept(xr,weights(f,s,a),mu)
    for i in range(len(rare)): out['memorization'].append(dict(fold=f,donor=str(don[rare[i]]),inside=inside[i].tolist(),**{a:keep[a][i].tolist() for a in keep}))
    ref=np.array([ci[c] for c in ids['reference_id']]); use=ids['query_label']=='gdT'; q=np.array([ci[c] for c in ids['query_id'][use]]); xq,xf=X[q][:,genes].astype(float),X[ref][:,genes].astype(float); types=np.unique(lab[ref]); marks=ids['gdT_markers']
    per=[]
    for s in range(3):
        rec={}
        for a in ['high','low','weighted']:
            W=weights(f,s,a); zq,zf=np.asarray(xq@W.T),np.asarray(xf@W.T); A,B,c2=positions(zq,zf,types,lab[ref]); old=np.load(root/'cell_tracking'/f'fold{f}'/f'relu_{s}_{a}'/'cell_metrics_original.npz')['centroid_margin'][use]; assert np.abs((B-A)/(B+A)-old).max()<1e-6
            p=np.load(folder/f'relu_{s}_{a}'/'predictions_gdT_logistic.npz'); assert (p['cell_id'][p['y']==1]==ids['query_id'][use]).all(); score=p['p'].ravel(); rank=np.zeros(len(q))
            for v in np.unique(p['donor']): neg=np.sort(score[(p['donor']==v)&(p['y']==0)]); m=p['donor'][p['y']==1]==v; sc=score[(p['donor']==v)&(p['y']==1)]; rank[m]=(np.searchsorted(neg,sc,'left')+np.searchsorted(neg,sc,'right'))/(2*len(neg))
            S=np.linalg.qr(W[:,marks])[0]; a1,b1,_=positions(zq@S,zf@S,types,lab[ref]); a2,b2,_=positions(zq-zq@S@S.T,zf-zf@S@S.T,types,lab[ref])
            rec[a]=dict(margin=(B-A)/(B+A),top=(B**2-A**2)/c2,bottom=(A+B)**2/c2,rank=rank,receptor=(b1-a1)/(b1+a1),rest=(b2-a2)/(b2+a2))
        per.append(rec)
    for i in range(len(q)): out['margins'].append(dict(fold=f,donor=str(don[q[i]]),**{a:{k:[float(per[s][a][k][i]) for s in range(3)] for k in per[0][a]} for a in ['high','low','weighted']}))
    print('fold',f,len(rare),len(q),file=sys.stderr,flush=True)
def cutoff(neg,budget=.01): v=np.sort(neg)[::-1]; return np.nextafter(v[int(np.floor(budget*len(v)))],np.inf)
def missed_at(pos,neg,k): v=np.sort(neg)[::-1]; return int((pos<=v[k]).sum())
out['examples']=[]
for f in range(4):
    for s in range(3):
        P={n:np.load(pred/f'Vd2_fold{f}_draw{s}'/f'{c}_relu_d50.npz') for n,c in [('140','AW'),('500','N500W')]}; assert (P['140']['test_ids']==P['500']['test_ids']).all(); y,g=P['140']['test_target']==1,P['140']['test_group']; T={n:P[n]['test_probability'].ravel() for n in P}; cut={n:cutoff(P[n]['validation_probability'].ravel()[P[n]['validation_target']==0]) for n in P}
        for v in [None]+sorted(set(g)):
            m=np.ones(len(y),bool) if v is None else g==v; pos,neg=m&y,m&~y; fp={n:int((T[n][neg]>=cut[n]).sum()) for n in P}
            out['examples'].append(dict(fold=f,draw=s,donor=v if v is None else str(v),cells=int(pos.sum()),others=int(neg.sum()),false_positives=fp,missed={n:int((T[n][pos]<cut[n]).sum()) for n in P},missed_matched={k:{n:missed_at(T[n][pos],T[n][neg],fp[k]) for n in P} for k in P},missed_at_rate={str(r):{n:missed_at(T[n][pos],T[n][neg],int(r*neg.sum())) for n in P} for r in [.005,.01,.02,.05]}))
json.dump(out,sys.stdout)
