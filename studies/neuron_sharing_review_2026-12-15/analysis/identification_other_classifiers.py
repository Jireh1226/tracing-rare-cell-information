from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, numpy as np, math, itertools
from scipy import stats
d=json.load(open(ROOT/'results/jarvis_eval3.json')); e2=json.load(open(ROOT/'results/jarvis_eval2.json'))
ARMS=['high','low','weighted']; SG=np.array(list(itertools.product([1,-1],repeat=15)))
def flip(x): return float((np.abs(SG@x)>=abs(x.sum())-1e-12).mean())
def table(get,recs,label,nd=3):
    v={(r['fold'],r['seed'],r['arm']):get(r) for r in recs}; ks=sorted({k[:2] for k in v}); A=np.array([[v[k+(a,)] for a in ARMS] for k in ks]); m=A.mean(0); d1,d2=A[:,1]-A[:,0],A[:,2]-A[:,1]; fo=np.array([k[0] for k in ks]); se=np.array([k[1] for k in ks]); n=len(ks)
    if n==15: p1,p2=flip(d1),flip(d2); ci=''
    else:
        us=sorted(set(se)); s1=np.array([d1[se==s].mean() for s in us]); s2=np.array([d2[se==s].mean() for s in us]); h=lambda x:stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/math.sqrt(len(x)); ci=f' seedCI rar [{s1.mean()-h(s1):+.{nd}f},{s1.mean()+h(s1):+.{nd}f}] wt [{s2.mean()-h(s2):+.{nd}f},{s2.mean()+h(s2):+.{nd}f}]'; p1=p2=float('nan')
    print(f"{label:44s} "+' '.join(f'{x:.{nd}f}' for x in m)+f" | rar {d1.mean():+.{nd}f} up {int((d1>0).sum())}/{n} p={p1:.4f} folds "+' '.join(f'{d1[fo==f].mean():+.{nd}f}' for f in range(3))+f" | wt {d2.mean():+.{nd}f} dn {int((d2<0).sum())}/{n} p={p2:.4f} folds "+' '.join(f'{d2[fo==f].mean():+.{nd}f}' for f in range(3))+ci)
    return A
mean=lambda r,c,k:np.mean([x[k] for x in r[c]])
H={m:[r for r in d['main'] if r['model']==m] for m in ['hidden','original','pca']}
# consistency with the second pass
x2={(r['model'],r['fold'],r['seed'],r['arm']):[q['ap'] for q in r['donors']] for r in e2['main'] if r['model']!='pca_clip'}
print('max difference from pass 2 in LR500 AP:',max(np.abs(np.array([q['ap'] for q in r['lr500']])-np.array(x2[(r['model'],r['fold'],r['seed'],r['arm'])])).max() for r in d['main']))
for m in H:
    print('=====',m)
    for c,nm in [('lr500','logistic, 500 reserved'),('lrall','logistic, all training-donor cells'),('hgb500','boosted trees, 500 reserved'),('hgb','boosted trees, all training-donor cells')]:
        table(lambda r:mean(r,c,'ap'),H[m],nm+' AP vs all'); 
    for c,nm in [('lrall','logistic all'),('hgb','boosted trees all')]:
        table(lambda r:mean(r,c,'ap_pre'),H[m],nm+' AP vs precursors'); table(lambda r:mean(r,c,'mono'),H[m],nm+' AUROC vs CD14 mono',4); table(lambda r:mean(r,c,'top'),H[m],nm+' share of top-n that is cDC2'); table(lambda r:mean(r,c,'top_mono'),H[m],nm+' share of top-n that is CD14 mono')
    table(lambda r:np.mean([q['own'] for q in r['nn']]),H[m],'15 nearest neighbours: share cDC2'); table(lambda r:np.mean([q['mono'] for q in r['nn']]),H[m],'15 nearest neighbours: share CD14 mono'); table(lambda r:np.mean([q['pre'] for q in r['nn']]),H[m],'15 nearest neighbours: share precursor'); table(lambda r:np.mean([q['major'] for q in r['nn']]),H[m],'cDC2 cells with cDC2-majority neighbours')
    for t in ['CD14 Mono','Pre-cDC','rest']:
        table(lambda r:np.mean(r['gap'][t]['test']),H[m],f'best unit gap vs {t} (test donors)'); table(lambda r:r['gap'][t]['train'],H[m],f'best unit gap vs {t} (training donors)'); table(lambda r:np.mean(r['gap'][t]['fisher']),H[m],f'linear-discriminant gap vs {t} (test)')
    for t in ['CD14 Mono','CD16 Mono','cDC1','Pre-cDC']: table(lambda r:r['cos'][t],H[m],f'centroid cosine cDC2 with {t}')
    table(lambda r:r['dist']['CD14 Mono'],H[m],'centroid distance to CD14 mono / own displacement')
print('expr',[(e['fold'],round(np.mean([x['ap'] for x in e['lrall']]),3),round(np.mean([x['ap_pre'] for x in e['lrall']]),3),e['iters']) for e in d['expr']],'mean over 8 donors',round(np.mean([x['ap'] for e in d['expr'] for x in e['lrall']]),3))
