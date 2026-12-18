"""Track held-out annotated cells through saved embeddings, without fitting models."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'4')
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
import json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits
from run_hao_readouts import digest,save
from audit_hao_markers import PANELS

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'output/hao';OUT=DATA/'cell_tracking'

def counts(mask):
    keys,n=np.unique(mask,return_counts=True)
    return {str(k):int(v) for k,v in zip(keys,n)}

def reference(rows,labels,donors):
    rng=np.random.default_rng(20261118);chosen=[]
    for label in np.unique(labels[rows]):
        pool=rows[labels[rows]==label];keys,ns=np.unique(donors[pool],return_counts=True)
        n=min(200,len(pool));ideal=n*ns/ns.sum();q=np.floor(ideal).astype(int)
        q[np.argsort(-(ideal-q),kind='stable')[:n-q.sum()]]+=1
        for key,n in zip(keys,q):chosen.extend(rng.choice(pool[donors[pool]==key],n,replace=False))
    return np.sort(chosen)

def norm2(x):return np.asarray(x.multiply(x).sum(1)).ravel() if sparse.issparse(x) else np.sum(x*x,axis=1)

def neighbors(query,ref,k=50):
    rn=norm2(ref);ix=[];distance=[]
    for start in range(0,query.shape[0],128):
        q=query[start:start+128];dot=q@ref.T
        if sparse.issparse(dot):dot=dot.toarray()
        d=np.maximum(norm2(q)[:,None]+rn[None,:]-2*np.asarray(dot),0)
        # Stable full sort gives deterministic index tie breaking.
        order=np.argsort(d,axis=1,kind='stable')[:,:k]
        ix.append(order);distance.append(np.sqrt(np.take_along_axis(d,order,axis=1)))
    return np.concatenate(ix),np.concatenate(distance)

def match_genes(x,train,markers):
    a=x[train].astype(float);mu=np.asarray(a.mean(0)).ravel()
    var=np.asarray(a.multiply(a).mean(0)).ravel()-mu**2
    detection=np.asarray((a>0).mean(0)).ravel()
    f=np.stack([np.log1p(mu),np.log1p(np.maximum(var,0)),detection],axis=1)
    sd=f.std(0);f=(f-f.mean(0))/np.where(sd>0,sd,1)
    used=set(np.concatenate(list(markers.values())).tolist());matched={}
    for target,cols in markers.items():
        result=[]
        for j in cols:
            distances=np.sum((f-f[j])**2,axis=1)
            distances[list(used)]=np.inf
            choice=int(np.argmin(distances));used.add(choice);result.append(choice)
        matched[target]=np.array(result)
    return matched

def load_fold(fold):
    meta=np.load(DATA/'metadata.npz');ci={c:i for i,c in enumerate(meta['cell_id'])};gi={g:i for i,g in enumerate(meta['gene_id'])}
    split=np.load(DATA/f'readouts_fold{fold}/split_seed0.npz')
    train=np.array([ci[c] for c in np.r_[split['representation_cells'],split['classifier_cells']]])
    test=np.array([ci[c] for c in split['test_cells']]);genes=np.array([gi[g] for g in split['genes']])
    x=sparse.load_npz(DATA/'log_tcells.npz')[:,genes].astype(np.float64)
    labels=meta['celltype.l2'];donors=meta['donor'];ref=reference(train,labels,donors)
    query=test[np.isin(labels[test],list(PANELS))]
    assert not set(donors[ref])&set(donors[query])
    marker={target:np.array([np.flatnonzero(meta['gene_symbol'][genes]==s)[0] for s in syms]) for target,syms in PANELS.items()}
    matched=match_genes(x,train,marker)
    return meta,x,genes,ref,query,marker,matched

def process(fold,stage):
    folder=OUT/f'fold{fold}';folder.mkdir(parents=True,exist_ok=True)
    meta,x,genes,ref,query,markers,matched=load_fold(fold)
    labels=meta['celltype.l2'];donors=meta['donor']
    identities=dict(reference_id=meta['cell_id'][ref],query_id=meta['cell_id'][query],
        reference_label=labels[ref],query_label=labels[query],query_donor=donors[query],gene_id=meta['gene_id'][genes],
        **{f'{t}_markers':v for t,v in markers.items()},**{f'{t}_matched':v for t,v in matched.items()})
    if (folder/'identities.npz').exists():
        previous=np.load(folder/'identities.npz')
        for key,value in identities.items():np.testing.assert_array_equal(value,previous[key])
    else:np.savez_compressed(folder/'identities.npz',**identities)
    save(folder/'reference.json',{'reference_counts':counts(labels[ref]),'reference_donors':counts(donors[ref]),
        'query_counts':counts(labels[query]),'matched_genes':{t:meta['gene_symbol'][genes][v].tolist() for t,v in matched.items()}})
    xr=x[ref];xq=x[query]
    models=[]
    if stage=='natural':
        models.append(('expression',None,None,None))
        pcpath=DATA/f'pca_refined_fold{fold}/pca_seed0.npz';pc=np.load(pcpath)
        for width in [20,50]:
            models.append((f'natural_PCA{width}',pc['components'][:width],pcpath,None))
            path=DATA/f'ae_fold{fold}/ae_seed0_width{width}.pt';state=torch.load(path,map_location='cpu',weights_only=True)
            models.append((f'natural_AE{width}',state['W'].numpy(),path,None))
    else:
        for seed in range(3):
            for cond in ['high','low','weighted']:
                for architecture in (['relu','linear'] if seed==0 else ['relu']):
                    unit=DATA/'rarity_mechanism'/f'fold{fold}/{architecture}_{seed}_{cond}'
                    assert (unit/'DONE.json').exists()
                    path=unit/'selected.pt';state=torch.load(path,map_location='cpu',weights_only=True)
                    models.append((f'{architecture}_{seed}_{cond}',state['W'].numpy(),path,None))
                    if architecture=='linear':
                        p=unit/'pca_reference.npz';pc=np.load(p)
                        models.append((f'PCA_0_{cond}',pc['components'],p,None))
    rows=[]
    for name,w,path,_ in models:
        dest=folder/name;dest.mkdir(exist_ok=False)
        save(dest/'LOCK.json',{'utc':datetime.now(timezone.utc).isoformat(),'script_hash':digest(__file__),
            'protocol_hash':digest(ROOT/'CELL_TRACKING_PROTOCOL.md'),'source':None if path is None else str(path.relative_to(ROOT)),
            'source_hash':None if path is None else digest(path)})
        r=xr if w is None else np.asarray(xr@w.T)
        q=xq if w is None else np.asarray(xq@w.T)
        types=np.unique(labels[ref])
        centroids=np.array([np.asarray(r[labels[ref]==t].mean(0)).ravel() for t in types])
        center=np.asarray(r.mean(0)).ravel();centered=centroids-center
        denom=np.linalg.norm(centered,axis=1);cos=np.divide(centered@centered.T,denom[:,None]*denom[None,:],out=np.zeros((len(types),len(types))),where=(denom[:,None]*denom[None,:])>0)
        if w is not None:
            rot,_=np.linalg.qr(np.random.default_rng(11).normal(size=(w.shape[0],w.shape[0])))
            np.testing.assert_allclose(np.sum((q[:10]-r[:10])**2,1),np.sum(((q[:10]-r[:10])@rot)**2,1),rtol=1e-10,atol=1e-9)
            profile_change=float(np.linalg.norm(centered-centered@rot)/max(np.linalg.norm(centered),1e-12))
            np.savez_compressed(dest/'coordinates.npz',reference=r,query=q,types=types,centroid_profiles=centered,
                centroid_cosine=cos,rotated_profiles=centered@rot,rotation=rot)
        else:profile_change=None
        for variant in ['original','markers_removed','matched_removed']:
            qq=q.copy()
            if variant!='original':
                for target in PANELS:
                    mask=labels[query]==target;cols=(markers if variant=='markers_removed' else matched)[target]
                    if w is None:
                        qq=qq.tolil();qq[np.ix_(mask,cols)]=0;qq=qq.tocsr()
                    else:qq[mask]-=np.asarray(xq[mask][:,cols]@w[:,cols].T)
            idx,dist=neighbors(qq,r)
            np.savez_compressed(dest/f'neighbors_{variant}.npz',indices=idx,distances=dist)
            squared=np.maximum(norm2(qq)[:,None]+np.sum(centroids**2,axis=1)[None,:]-2*np.asarray(qq@centroids.T),0)
            own=np.array([np.flatnonzero(types==t)[0] for t in labels[query]])
            od=np.sqrt(squared[np.arange(len(query)),own]);squared[np.arange(len(query)),own]=np.inf
            closest=np.argmin(squared,axis=1);other=np.sqrt(np.min(squared,axis=1))
            margin=(other-od)/np.maximum(other+od,1e-12)
            purity={k:np.mean(labels[ref][idx[:,:k]]==labels[query][:,None],axis=1) for k in [15,50]}
            np.savez_compressed(dest/f'cell_metrics_{variant}.npz',purity15=purity[15],purity50=purity[50],
                centroid_margin=margin,nearest_other_type=types[closest])
            for target in PANELS:
                for donor in np.unique(donors[query]):
                    mask=(labels[query]==target)&(donors[query]==donor)
                    if not mask.any():continue
                    row={'fold':fold,'model':name,'variant':variant,'target':target,'donor':str(donor),
                        'cells':int(mask.sum()),'purity15':float(purity[15][mask].mean()),'purity50':float(purity[50][mask].mean()),
                        'centroid_margin':float(margin[mask].mean()),'neighbor_types':counts(labels[ref][idx[mask,:15]].ravel())}
                    rows.append(row)
        save(dest/'DONE.json',{'status':'complete','coordinate_profile_change_under_rotation':profile_change})
        save(folder/f'PROGRESS_{stage}.json',rows);print('TRACKED',fold,name,flush=True)
    save(folder/f'RESULTS_{stage}.json',rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['natural','controlled'],required=True);ap.add_argument('--folds',nargs='+',type=int,required=True)
    args=ap.parse_args();torch.set_num_threads(4)
    with threadpool_limits(4):
        for f in args.folds:process(f,args.stage)
