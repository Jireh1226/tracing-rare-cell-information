from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, numpy as np, math, itertools
from scipy import stats
d=json.load(open(ROOT/'results/jarvis_eval2.json'))
ARMS=['high','low','weighted']; A=d['archive']
print('== ORIGINAL FORTY-SEED ENCODERS (h=Wx, selected checkpoints)')
seeds=sorted({r['seed'] for r in A}); print('seeds',len(seeds),seeds[0],seeds[-1],'records',len(A))
def rep(get,label,nd=3,sub=None):
    v={(r['fold'],r['seed'],r['arm']):get(r) for r in A if (sub is None or r['seed'] in sub)}
    ks=sorted({k[:2] for k in v}); B=np.array([[v[k+(a,)] for a in ARMS] for k in ks]); m=B.mean(0); d1,d2=B[:,1]-B[:,0],B[:,2]-B[:,1]; fo=np.array([k[0] for k in ks]); se=np.array([k[1] for k in ks])
    # by seed (average folds) and by fold
    us=sorted(set(se)); s1=np.array([d1[se==s].mean() for s in us]); s2=np.array([d2[se==s].mean() for s in us])
    ci=lambda x:(x.mean(),*(x.mean()+np.array([-1,1])*stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/math.sqrt(len(x))))
    f1=[d1[fo==f].mean() for f in range(3)]; f2=[d2[fo==f].mean() for f in range(3)]
    print(f"{label:30s} "+' '.join(f'{x:.{nd}f}' for x in m)+f" | rar {d1.mean():+.{nd}f} up {int((d1>0).sum())}/{len(d1)} seed CI [{ci(s1)[1]:+.{nd}f},{ci(s1)[2]:+.{nd}f}] folds "+' '.join(f'{x:+.{nd}f}' for x in f1)+f" | wt {d2.mean():+.{nd}f} dn {int((d2<0).sum())}/{len(d2)} seed CI [{ci(s2)[1]:+.{nd}f},{ci(s2)[2]:+.{nd}f}] folds "+' '.join(f'{x:+.{nd}f}' for x in f2))
rep(lambda r:np.mean(r['ap']),'AP vs all marrow')
rep(lambda r:np.mean(r['ap_pre']),'AP vs precursors')
rep(lambda r:np.mean(r['mono']),'AUROC vs CD14 mono',4)
rep(lambda r:np.mean([x for x in r['cd16'] if x is not None]),'AUROC vs CD16 mono',4)
rep(lambda r:np.mean(r['pre']),'AUROC vs precursors',4)
rep(lambda r:r['miss'],'missed (of fold total)',1)
rep(lambda r:r['fp'],'false positives',1)
# per donor
donors={0:3,1:2,2:3}
print('per-donor AP vs all, mean over 40 seeds')
for f in range(3):
    for j in range(donors[f]):
        m=[np.mean([r['ap'][j] for r in A if r['fold']==f and r['arm']==a]) for a in ARMS]; print('  fold',f,'donor idx',j,[round(x,3) for x in m])
tot={a:[sum(r['miss'] for r in A if r['arm']==a and r['seed']==s) for s in seeds] for a in ARMS}
fp={a:[sum(r['fp'] for r in A if r['arm']==a and r['seed']==s) for s in seeds] for a in ARMS}
for a in ARMS: print(a,'missed of 2580: mean',np.mean(tot[a]).round(1),'range',min(tot[a]),max(tot[a]),'| false positives mean',np.mean(fp[a]).round(1))
t=np.array(tot['low'])-np.array(tot['high']); w=np.array(tot['weighted'])-np.array(tot['low']); print('paired by seed: rarity',t.mean(),'up',(t>0).sum(),'/40; weighting',w.mean(),'down',(w<0).sum(),'/40')
# hidden: per donor + counts
M=[r for r in d['main'] if r['model']=='hidden']
print('== hidden ReLU: counts at cutoff allowing 1% of ALL validation non-cDC2')
for mod in ['hidden','original','pca']:
    M=[r for r in d['main'] if r['model']==mod]
    for a in ARMS:
        q=[sum(x['miss'] for r in M if r['arm']==a and r['seed']==s for x in r['donors']) for s in range(10000,10005)]; g=[sum(x['fp'] for r in M if r['arm']==a and r['seed']==s for x in r['donors']) for s in range(10000,10005)]; nn=sum(x['nneg'] for r in M if r['arm']==a and r['seed']==10000 for x in r['donors'])
        print(mod,a,'missed',q,'mean',np.mean(q),'fp',g,'rate',[round(z/nn,4) for z in g])
for e in d['expr']: print('original genes fold',e['fold'],'missed',sum(x['miss'] for x in e['donors']),'fp',sum(x['fp'] for x in e['donors']),'nneg',sum(x['nneg'] for x in e['donors']))
print('original genes total missed',sum(x['miss'] for e in d['expr'] for x in e['donors']),'fp rate',sum(x['fp'] for e in d['expr'] for x in e['donors'])/sum(x['nneg'] for e in d['expr'] for x in e['donors']),'AP vs all mean over 8 donors',np.mean([x['ap'] for e in d['expr'] for x in e['donors']]))
M=[r for r in d['main'] if r['model']=='hidden']
up=0;n=0
for f in range(3):
    for j in range(donors[f]):
        for s in range(10000,10005):
            g={r['arm']:r['donors'][j]['ap'] for r in M if r['fold']==f and r['seed']==s}; up+=(g['low']<g['high'])and(g['weighted']>g['low']); n+=1
        m=[np.mean([r['donors'][j]['ap'] for r in M if r['fold']==f and r['arm']==a]) for a in ARMS]; print('  hidden donor',[r['donors'][j]['donor'] for r in M if r['fold']==f][0],[round(x,3) for x in m],'prevalence',round([r['donors'][j]['n']/(r['donors'][j]['n']+r['donors'][j]['nneg']) for r in M if r['fold']==f][0],4))
print('donor-seed pairs falling then recovering',up,'of',n)
# donors weighted equally (8 donors) as in the report
for mod in ['hidden','original','pca']:
    M=[r for r in d['main'] if r['model']==mod]
    print(mod,'AP vs all, 8 donors equal:',[round(np.mean([np.mean([r['donors'][j]['ap'] for r in M if r['fold']==f and r['arm']==a]) for f in range(3) for j in range(donors[f])]),3) for a in ARMS],'| vs precursors',[round(np.mean([np.mean([r['donors'][j]['ap_pre'] for r in M if r['fold']==f and r['arm']==a]) for f in range(3) for j in range(donors[f])]),3) for a in ARMS])
