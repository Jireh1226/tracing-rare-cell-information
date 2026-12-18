from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# The sparsity contrast: same loss share (5%), prevalence 5% versus 0.5% = "high" versus "weighted"
import json, numpy as np, math, itertools
from scipy import stats
B=str(ROOT/'results')+'/'; A=['high','low','weighted']; nd={0:3,1:2,2:3}; SG=np.array(list(itertools.product([1,-1],repeat=15)))
def line(label,v,nd_=3):
    ks=sorted({k[:2] for k in v}); Q=np.array([[v[k+(a,)] for a in A] for k in ks]); d=Q[:,2]-Q[:,0]; n=len(d); h=stats.t.ppf(.975,n-1)*d.std(ddof=1)/math.sqrt(n); p=float((np.abs(SG@d)>=abs(d.sum())-1e-12).mean()) if n==15 else stats.ttest_1samp(d,0).pvalue
    lo=Q[:,1]-Q[:,0]
    print(f"{label:58s} high {Q[:,0].mean():.{nd_}f}  weighted {Q[:,2].mean():.{nd_}f} | sparsity at equal loss share {d.mean():+.{nd_}f} [{d.mean()-h:+.{nd_}f}, {d.mean()+h:+.{nd_}f}] up {(d>0).sum()}/{n} p={p:.3f} | (rarity with uniform loss {lo.mean():+.{nd_}f})")
O=json.load(open(PROJECT/'neuron_sharing_2026-12-15/tests/observed.json')); R=O['rows'] if isinstance(O,dict) else O; print(list(R[0].keys())[:14])
def S(a,b): a,b=np.maximum(a,0),np.maximum(b,0); return np.minimum(a/a.sum(),b/b.sum()).sum()
e2=json.load(open(B+'jarvis_eval2.json')); e3=json.load(open(B+'jarvis_eval3.json')); e4=json.load(open(B+'jarvis_eval4.json')); e1=json.load(open(B+'jarvis_eval.json'))['fits']
k=lambda r:(r['fold'],r['seed'],r['arm'])
for m in ['hidden','original']:
    print('=====',m)
    line('S, mean replacement (primary), pooled from my evaluation',{k(r):r['S'] for r in e1 if r['model']==m})
    line('genes recovered only by the ReLU decoder (of 2,000)',{k(r):r['all']['only_relu'] for r in e4 if r['model']==m},1)
    line('40 markers recovered only by the ReLU decoder',{k(r):int(((np.array(r['all']['net'])>=.5)&(np.array(r['all']['lin'])<.5)).sum()) for r in e4 if r['model']==m},2)
    H=[r for r in e2['main'] if r['model']==m]
    line('AP, cDC2 vs all marrow',{k(r):np.mean([x['ap'] for x in r['donors']]) for r in H}); line('cDC2 marker error / training-mean error',{k(r):r['groups']['cDC2']['mse']/r['groups']['cDC2']['ref'] for r in H}); line('predicted share of the true cDC2 marker shift',{k(r):r['groups']['cDC2']['gain'] for r in H}); line('retained cDC2-CD14 difference, cDC2 panel',{k(r):r['contrast']['CD14 Mono|cDC2 panel'] for r in H}); line('basis-free overlap with monocyte direction',{k(r):(np.dot(r['dirs']['cDC2']['u'],r['dirs']['mono']['u']))**2 for r in H}); line('basis-free overlap with precursor direction',{k(r):(np.dot(r['dirs']['cDC2']['u'],r['dirs']['pre']['u']))**2 for r in H})
line('forty-seed encoders: AP vs all marrow',{k(r):np.mean(r['ap']) for r in e2['archive']})
# seed-level CI for the forty seeds
v={k(r):np.mean(r['ap']) for r in e2['archive']}; S_=sorted({q[1] for q in v}); d=np.array([np.mean([v[(f,s,'weighted')]-v[(f,s,'high')] for f in range(3)]) for s in S_]); h=stats.t.ppf(.975,39)*d.std(ddof=1)/math.sqrt(40); print('forty-seed, seed-level: %.4f [%.4f, %.4f] up %d/40'%(d.mean(),d.mean()-h,d.mean()+h,(d>0).sum()))
P=json.load(open(PROJECT/'rare_cells_execution_2026-11-14/analysis_v1/RESULTS.json'))['records']
for fam in ['linear','mlp']: line(f'five-seed study, {fam}: all-cell AP at d=8',{(x['fold'],x['seed'],x['condition']):np.mean([z['identification'][fam]['all_cell_AP'] for z in x['donors'].values()]) for x in P if x['width']==8 and x['model']=='relu'})
