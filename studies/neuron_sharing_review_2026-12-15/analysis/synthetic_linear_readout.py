from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# Synthetic only: does "network decoder versus best linear readout of the SAME eight activations" classify known cases correctly?
import numpy as np, json
relu=lambda v:np.maximum(v,0)
def train(x,seed,width=8,epochs=100,lr=1e-3,bs=512):
    g=x.shape[1]; r=np.random.default_rng(seed); W=r.normal(size=(width,g))/np.sqrt(g); b=np.zeros(g); m=[np.zeros_like(W),np.zeros_like(b)]; v=[np.zeros_like(W),np.zeros_like(b)]; t=0; o=np.random.default_rng(seed+70000)
    for ep in range(epochs):
        ix=o.permutation(len(x))
        for k in range(0,len(x),bs):
            z=x[ix[k:k+bs]]; a=z@W.T; h=relu(a); p=h@W+b; y=relu(p); e=2*(y-z)*(p>0)/z.size
            gh=(e@W.T)*(a>0); gW=h.T@e+gh.T@z; gb=e.sum(0); t+=1
            for i,(par,gr) in enumerate([(W,gW),(b,gb)]):
                m[i]=.9*m[i]+.1*gr; v[i]=.999*v[i]+.001*gr*gr; par-=lr*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.999**t))+1e-8)
    return W,b
r2=lambda x,y:1-np.square(x-y).mean(0)/x.var(0)
def data(kind,seed,n=40000):
    r=np.random.default_rng(seed+91)
    if kind=='24 independent sparse (superposition)': return r.uniform(size=(n,24))*(r.random((n,24))<.03)
    if kind=='8 sources x3 copies (no superposition)': return np.repeat(r.uniform(size=(n,8))*(r.random((n,8))<.03),3,1)
    if kind=='one trajectory, 24 genes peak in turn':
        t=r.uniform(size=(n,1)); c=np.linspace(0,1,24)[None]; return relu(1-np.abs(t-c)/.08)
    if kind=='5 dense factors floored at zero':
        A=np.random.default_rng(seed).normal(size=(5,24)); return relu(r.normal(size=(n,5))@A/np.sqrt(5)-.5)
    if kind=='5 dense factors, no floor needed':
        A=np.random.default_rng(seed).normal(size=(5,24)); z=r.normal(size=(n,5))@A/np.sqrt(5); return z-z.min()+.1
out={}
for kind in ['24 independent sparse (superposition)','8 sources x3 copies (no superposition)','one trajectory, 24 genes peak in turn','5 dense factors floored at zero','5 dense factors, no floor needed']:
    L=[]
    for s in range(5):
        x=data(kind,s); tr,te=x[:20000],x[20000:]; W,b=train(tr,s); H,Ht=relu(tr@W.T),relu(te@W.T); net=r2(te,relu(Ht@W+b)); A=np.c_[H,np.ones(len(H))]; B=np.linalg.lstsq(A,tr,rcond=None)[0]; lin=r2(te,np.c_[Ht,np.ones(len(Ht))]@B); linf=r2(te,relu(np.c_[Ht,np.ones(len(Ht))]@B))
        L.append([net.mean(),lin.mean(),linf.mean(),((net>=.5)&(lin<.5)).sum(),(net-lin).mean(),((net>=.5)&(lin>=.5)).sum()])
    L=np.array(L); out[kind]=L.tolist(); print(f"{kind:42s} network R2 {L[:,0].mean():.3f} | best linear readout {L[:,1].mean():.3f} | linear+floor {L[:,2].mean():.3f} | inputs only the ReLU decoder recovers (net>=.5, linear<.5): {L[:,3].mean():.1f}/24 | linear already recovers {L[:,5].mean():.1f}/24",flush=True)
json.dump(out,open(ROOT/'results/synthetic_linear_readout.json','w'))
