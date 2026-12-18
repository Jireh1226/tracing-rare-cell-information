from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# The six predictions in PREDICTIONS_35_seeds.md on seeds 10005 to 10039, then the exploratory classifier and flexible-regressor checks.
import json, numpy as np
from scipy import stats
R=json.load(open(ROOT/'results/jarvis_eval8.json')); A=['high','low','weighted']; K=20; iu=np.triu_indices(K,1); top={r['fold']:r['top'] for r in R if r['model']=='programs'}; dc={f:top[f].index('cDC2') for f in top}
print('programs by fold (cell type with the highest mean score):'); [print('  ',f,top[f]) for f in top]
def cosrow(r): M=np.zeros((K,K)); M[iu]=r['cos']; M=M+M.T; return M[dc[r['fold']]]
def line(t,model,seeds,fn,d=3,verbose=True):
    G={(r['seed'],r['arm'],r['fold']):fn(r) for r in R if r['model']==model and r.get('seed') in seeds}; S=sorted({k[0] for k in G}); w={0:3,1:2,2:3}
    M=np.array([[np.mean([G[(s,a,f)] for f in range(3)]) for a in A] for s in S]); o=[]
    for x in [M[:,1]-M[:,0],M[:,2]-M[:,1]]:
        h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)); o.append((x.mean(),x.mean()-h,x.mean()+h,(x>0).sum(),len(x)))
    if verbose: print(f'   {t:60s}',' '.join(f'{v:.{d}f}' for v in M.mean(0)),'|',' | '.join(f'{n} {m:+.3f} [{l:+.3f},{u:+.3f}] up {c}/{k}' for n,(m,l,u,c,k) in zip(['rarity','weighting'],o)))
    return M,o
new,old,all40=range(10005,10040),range(10000,10005),range(10000,10040)
tests=[('1. total recovered over 20 programs (linear limit 8)',lambda r:sum(r['own'])),('   programs at least half recovered',lambda r:(np.array(r['own'])>=.5).sum()),('   same, best linear readout',lambda r:(np.array(r['linear'])>=.5).sum()),
 ('2. dendritic program, best linear readout',lambda r:r['linear'][dc[r['fold']]]),('3. dendritic program, ReLU output',lambda r:r['own'][dc[r['fold']]]),('4. dendritic program, output minus linear',lambda r:r['own'][dc[r['fold']]]-r['linear'][dc[r['fold']]]),
 ('5. dendritic direction, rms cosine with the other 19',lambda r:np.sqrt((cosrow(r)**2).sum()/19)),('   dendritic direction, closest other program',lambda r:np.max(cosrow(r))),('6. other 19 programs, ReLU output, mean',lambda r:np.mean(np.delete(r['own'],dc[r['fold']]))),('   other 19 programs, output minus linear, mean',lambda r:np.mean(np.delete(np.array(r['own'])-np.array(r['linear']),dc[r['fold']])))]
for n,S in [('35 NEW SEEDS (10005-10039), original model',new),('five seeds already seen, same model and checkpoints',old)]:
    print('=====',n); [line(t,'original',S,fn) for t,fn in tests]
mn=min(sum(r['own']) for r in R if r['model']=='original' and r['seed'] in new); print('lowest total recovered in any of the',sum(r['model']=='original' and r['seed'] in new for r in R),'new-seed fits:',round(mn,2))
print('===== change by fold on the 35 new seeds, output minus linear for the dendritic program')
for f in range(3):
    G={(r['seed'],r['arm']):r['own'][dc[f]]-r['linear'][dc[f]] for r in R if r['model']=='original' and r['fold']==f and r['seed'] in new}; M=np.array([[G[(s,a)] for a in A] for s in new]); print('   fold',f,np.round(M.mean(0),3),'rises with rarity in',(M[:,1]>M[:,0]).sum(),'falls with weighting in',(M[:,2]<M[:,1]).sum(),'of 35')
print('===== flexible regressor (20 nearest training cells) versus the model output, five seeds')
for m in ['original','hidden','pca']:
    print(m); line('programs at least half recovered: flexible regressor',m,old,lambda r:(np.array(r['knn'])>=.5).sum()); line('total recovered: flexible regressor',m,old,lambda r:sum(r['knn'])); line('dendritic program: flexible regressor',m,old,lambda r:r['knn'][dc[r['fold']]]); line('programs at least half recovered: own output',m,old,lambda r:(np.array(r['floored' if m=='pca' else 'own'])>=.5).sum())
print('===== average precision, cDC2 against all marrow, logistic regression on 500 reserved cells; eight donors weighted equally')
def donor(model,seeds,key,ref):
    G={(r['seed'],r['arm'],r['fold']):r[key][ref] for r in R if r['model']==model and r.get('seed') in seeds}; S=sorted({k[0] for k in G}); M=np.array([[np.mean(sum([G[(s,a,f)] for f in range(3)],[])) for a in A] for s in S]); o=[]
    for x in [M[:,1]-M[:,0],M[:,2]-M[:,1]]: h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)); o.append(f'{x.mean():+.3f} [{x.mean()-h:+.3f},{x.mean()+h:+.3f}] up {(x>0).sum()}/{len(x)}')
    print(f'   {model:9s} {key:15s} {"all marrow" if ref=="all" else "precursors":11s}',' '.join(f'{v:.3f}' for v in M.mean(0)),'| rarity',o[0],'| weighting',o[1]); return M
for ref in ['all','pre']:
    for m,S in [('original',all40),('hidden',old),('pca',old)]:
        a,b=donor(m,S,'ap_activations',ref),donor(m,S,'ap_output',ref); x=(b[:,1]-b[:,0])-(a[:,1]-a[:,0]); print('       fall with rarity is smaller on the output by',round(x.mean(),3),'in',(x>0).sum(),'of',len(x),'seeds')
print('   original genes, 500 cells:',round(np.mean(sum([r['ap']['all'] for r in R if r['model']=='genes'],[])),3))
print('===== programs that only the ReLU decoder recovers (output >= cutoff, best linear readout below it), of 20')
for c in [.5,.6,.7]: line(f'35 new seeds, original model, cutoff {c}','original',new,lambda r:((np.array(r['own'])>=c)&(np.array(r['linear'])<c)).sum(),1)
for q,t in [('own','own output'),('floored','own output floored at zero')]: line(f'PCA, programs at least half recovered by its {t}','pca',old,lambda r:(np.array(r[q])>=.5).sum(),1)
line('PCA, dendritic program, best linear readout','pca',old,lambda r:r['linear'][dc[r['fold']]]); line('PCA, dendritic program, flexible minus linear','pca',old,lambda r:r['knn'][dc[r['fold']]]-r['linear'][dc[r['fold']]]); line('original model, dendritic program, flexible minus linear','original',old,lambda r:r['knn'][dc[r['fold']]]-r['linear'][dc[r['fold']]])
print('angle to the closest other program, all 20 programs, original model, 35 new seeds (degrees):',round(np.mean([np.degrees(np.arccos(np.clip(np.max(np.abs((lambda M:M+M.T)(np.array([[0.]*K]*K)+__import__('scipy.sparse',fromlist=['x']).coo_matrix((r['cos'],iu),shape=(K,K)).toarray())),0),0,1))).mean() for r in R if r['model']=='original' and r['seed'] in new]),1))
