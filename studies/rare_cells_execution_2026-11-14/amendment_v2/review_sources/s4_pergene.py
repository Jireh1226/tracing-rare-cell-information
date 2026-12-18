# Reviewer recalculation (local, read-only): per-gene D and retention contrasts from analysis_v1 records.
# Run from the local execution folder: python3 s4_pergene.py
import json,glob,numpy as np,csv,collections
from scipy.stats import t
recs={}
for f in glob.glob('analysis_v1/f*_s*_d*_*.json'):
    r=json.load(open(f)); recs[(r['model'],r['width'],r['fold'],r['seed'],r['condition'])]=r
names=collections.defaultdict(dict)
for row in csv.DictReader(open('marker_context_v1/marker_annotations.csv')):
    if row['panel']=='cDC2': names[int(row['fold'])][row['original_symbol']]=int(row['rank'])-1
def ci(v):
    v=np.asarray(v,float); h=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)); return v.mean(),v.mean()-h,v.mean()+h
common=set(names[0])&set(names[1])&set(names[2])
def gm(r,g,kind):
    j=names[r['fold']][g]
    if kind=='D': return r['geometry']['marker_D'][j]
    return np.mean([1-d['errors']['target']['per_gene_mse'][j]/d['errors']['target']['per_gene_mean_predictor_mse'][j] for d in r['donors'].values()])
for model,width in [('relu',8),('linear',8),('relu',128)]:
    print('\n===',model,width)
    for g in sorted(common,key=lambda g:names[0][g]):
        out=[]
        for a,b in [('low','high'),('weighted','low')]:
            v=[np.mean([gm(recs[(model,width,f,s,a)],g,'D')-gm(recs[(model,width,f,s,b)],g,'D') for f in range(3)]) for s in range(5)]
            base=np.mean([gm(recs[(model,width,f,s,'high')],g,'D') for f in range(3) for s in range(5)])
            m,l,h=ci(v); out.append('%+6.1f%% [%+6.1f,%+6.1f]'%(100*m/base,100*l/base,100*h/base))
        rets=[np.mean([gm(recs[(model,width,f,s,c)],g,'ret') for f in range(3) for s in range(5)]) for c in ['high','low','weighted']]
        print('%-9s D low-high %s | D weighted-low %s | retention 5%%/0.5%%/weighted %.3f %.3f %.3f'%(g,out[0],out[1],*rets))
