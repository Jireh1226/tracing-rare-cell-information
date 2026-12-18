from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import sys; sys.path.insert(0,str(ROOT/'analysis'))
from sharing_score import *
from math import sqrt
def norm(x): x=np.maximum(x,0); return x/x.sum(-1,keepdims=True)
def cosine(c,p): c,p=np.maximum(c,0),np.maximum(p,0); return (c*p).sum(-1)/np.sqrt((c**2).sum(-1)*(p**2).sum(-1))
def horn(c,p): c,p=norm(c),norm(p); return 2*(c*p).sum(-1)/((c**2).sum(-1)+(p**2).sum(-1))   # Morisita-Horn
def bhat(c,p): return np.sqrt(norm(c)*norm(p)).sum(-1)
def spearman(c,p):
    r=lambda a:np.argsort(np.argsort(a,-1),-1).astype(float)
    a,b=r(c),r(p); a-=3.5;b-=3.5; return (a*b).sum(-1)/np.sqrt((a**2).sum(-1)*(b**2).sum(-1))
def directed(c,p): return (norm(c)*norm(p)).sum(-1)    # cDC2 damage weighted by the neuron's precursor share
IDX={'proportional overlap S':S,'cosine':cosine,'Morisita-Horn':horn,'Bhattacharyya':bhat,'rank correlation':spearman,'cDC2 share x precursor share':directed}
rows=[]
for model,ep in [('hidden',100),('hidden',50),('hidden',25),('original',100)]:
    for how in ['mean','zero']:
        c,p=arr(model,ep,how,'target'),arr(model,ep,how,'precursor')
        for nm,f in IDX.items():
            x=f(c,p); F=fitlevel(x); a=F[:,:,1]-F[:,:,0]; b=F[:,:,2]-F[:,:,1]
            t1=a.mean()/(a.std(ddof=1)/sqrt(15)); t2=b.mean()/(b.std(ddof=1)/sqrt(15))
            h1=int((a.mean(1)>0).sum()); h2=int((b.mean(1)<0).sum())
            rows.append((model,ep,how,nm,x.mean((0,1)),a.mean(),t1,h1,b.mean(),t2,h2))
print(f"{'model':9s}{'ep':>4s} {'interv':6s} {'index':30s} {'means':26s} {'rarity':>8s} {'t':>6s} folds | {'weight':>8s} {'t':>6s} folds")
for r in rows:
    print(f"{r[0]:9s}{r[1]:4d} {r[2]:6s} {r[3]:30s} {str(np.round(r[4],3)):26s} {r[5]:+8.3f} {r[6]:+6.2f}  {r[7]}/3  | {r[8]:+8.3f} {r[9]:+6.2f}  {r[10]}/3")
import collections
for model in ['hidden','original']:
    sel=[r for r in rows if r[0]==model]
    print(model,'specs',len(sel),'H1 passes 3/3:',sum(r[7]==3 for r in sel),' H2 passes 3/3:',sum(r[10]==3 for r in sel),' both:',sum(r[7]==3 and r[10]==3 for r in sel),' |t|>2:',sum(abs(r[6])>2 for r in sel),sum(abs(r[9])>2 for r in sel))
