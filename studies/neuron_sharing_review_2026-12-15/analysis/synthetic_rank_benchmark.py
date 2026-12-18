from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# Synthetic only. Same 24-input, eight-neuron tied network and training budget as tests/capacity.py, written in numpy (Adam by hand).
import numpy as np, sys, json
relu=lambda v:np.maximum(v,0)
def train(x,seed,width=8,epochs=100,lr=1e-3,bs=512,hidden=True):
    g=x.shape[1]; r=np.random.default_rng(seed); W=r.normal(size=(width,g))/np.sqrt(g); b=np.zeros(g); m=[np.zeros_like(W),np.zeros_like(b)]; v=[np.zeros_like(W),np.zeros_like(b)]; t=0; o=np.random.default_rng(seed+70000)
    for ep in range(epochs):
        ix=o.permutation(len(x))
        for k in range(0,len(x),bs):
            z=x[ix[k:k+bs]]; a=z@W.T; h=relu(a) if hidden else a; p=h@W+b; y=relu(p); e=2*(y-z)*(p>0)/z.size
            gh=e@W.T; gh=gh*(a>0) if hidden else gh; gW=h.T@e+gh.T@z; gb=e.sum(0); t+=1
            for i,(par,gr) in enumerate([(W,gW),(b,gb)]):
                m[i]=.9*m[i]+.1*gr; v[i]=.999*v[i]+.001*gr*gr; par-=lr*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.999**t))+1e-8)
    return lambda q:relu((relu(q@W.T) if hidden else q@W.T)@W+b)
def skill(x,y): return 1-np.square(x-y).sum()/np.square(x-x.mean(0)).sum()
def limit(x,k=8): c=x-x.mean(0); e=np.linalg.eigvalsh(c.T@c); return e[-k:].sum()/e.sum()
def pcafit(tr,te,k=8,clip=False):
    mu=tr.mean(0); c=tr-mu; w,V=np.linalg.eigh(c.T@c); V=V[:,-k:]; r=mu+(te-mu)@V@V.T; return relu(r) if clip else r
def data(kind,seed,n=40000):
    r=np.random.default_rng(seed+91)
    if kind=='24 independent sparse inputs': return r.uniform(size=(n,24))*(r.random((n,24))<.03)
    if kind=='8 sources, each copied 3 times': return np.repeat(r.uniform(size=(n,8))*(r.random((n,8))<.03),3,1)
    if kind=='one trajectory (1 factor), 24 genes peak in turn':
        t=r.uniform(size=(n,1)); c=np.linspace(0,1,24)[None]; return relu(1-np.abs(t-c)/.08)
    if kind=='5 dense factors, outputs floored at zero':
        A=np.random.default_rng(seed).normal(size=(5,24)); return relu(r.normal(size=(n,5))@A/np.sqrt(5)-.5)
res={}
for kind in ['24 independent sparse inputs','8 sources, each copied 3 times','one trajectory (1 factor), 24 genes peak in turn','5 dense factors, outputs floored at zero']:
    L=[]
    for s in range(5):
        x=data(kind,s); tr,te=x[:20000],x[20000:]; f=train(tr,s); y=f(te); L.append([skill(te,y),limit(te),skill(te,pcafit(tr,te)),skill(te,pcafit(tr,te,clip=True)),float(np.mean(1-np.square(te-y).mean(0)/te.var(0)>.5)*24)]+([ (skill(te[:,:m],y[:,:m])-limit(te[:,:m])) for m in (8,10,12,16,24)] if kind.startswith('24') else []))
    L=np.array(L); res[kind]=L.tolist(); print(f"{kind:52s} network {L[:,0].mean():.3f}  best rank-8 on test {L[:,1].mean():.3f}  margin {np.mean(L[:,0]-L[:,1]):+.3f} (passes in {int((L[:,0]>L[:,1]).sum())}/5)  PCA train-fit {L[:,2].mean():.3f}  PCA+floor {L[:,3].mean():.3f}  inputs with R2>0.5 {L[:,4].mean():.1f}",flush=True)
    if kind.startswith('24'): print('    same network scored on only m of its 24 inputs: margin over the best rank-8 fit of those m:',dict(zip((8,10,12,16,24),np.round(L[:,5:].mean(0),3))),flush=True)
json.dump(res,open(ROOT/'results/synthetic_rank_benchmark.json','w'))
