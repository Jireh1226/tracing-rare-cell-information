# The classifier of 6_classifier.py for many settings at once: same starting weights, batch order, loss, AdamW steps and early stopping as fit() there.
import numpy as np, torch
F=np.float32
def start(seed,width=64):
    torch.manual_seed(seed); a=torch.nn.Linear(50,width); b=torch.nn.Linear(width,1); c=torch.nn.Linear(50,1,bias=False); return [q.detach().numpy().astype(F).copy() for q in (a.weight.T,a.bias,b.weight[0],b.bias,c.weight[0])]
def log_losses(P,y,dv):
    "Mean over donors of the log loss, one value per setting. P: cells x settings."
    P=np.clip(P.astype(float),np.finfo(float).eps,1-np.finfo(float).eps); l=-np.where(y[:,None]==1,np.log(P),np.log1p(-P)); return np.mean([l[dv==d].mean(0) for d in np.unique(dv)],0)
def fit_all(x,y,xv,yv,dv,xt,settings,seed,epochs=80,patience=10,batch=1024):
    "Returns predictions on xv and xt, cells x settings."
    x,xv,xt=[np.ascontiguousarray(q,F) for q in (x,xv,xt)]; y=y.astype(F); S=len(settings); lr,pen=[np.array([q[i] for q in settings],F) for i in (0,1)]; direct=np.array([q[2] for q in settings]); ini=start(seed); w=64
    W=[np.stack([ini[0]]*S),np.stack([ini[1]]*S),np.stack([ini[2]]*S),np.repeat(ini[3],S),np.stack([ini[4]]*S)*direct[:,None]]; M=[np.zeros_like(q) for q in W]; V=[np.zeros_like(q) for q in W]; rng=np.random.default_rng(seed); best,bad,live=np.full(S,np.inf),np.zeros(S,int),np.ones(S,bool); keep=[q.copy() for q in W]; t=0
    def out(X,P,s): h=X@P[0][s]; h+=P[1][s]; np.maximum(h,0,out=h); z=h@P[2][s]; z+=P[3][s]; return z+X@P[4][s] if direct[s] else z
    sig=lambda z:1/(1+np.exp(-z))
    for ep in range(epochs):
        o=rng.permutation(len(x))
        for j in range(0,len(x),batch):
            ix=o[j:j+batch]; X,Y=x[ix],y[ix]; n=len(ix); t+=1; c1,c2=1-.9**t,(1-.999**t)**.5
            for s in np.flatnonzero(live):
                h=X@W[0][s]; h+=W[1][s]; on=h>0; h*=on; z=h@W[2][s]; z+=W[3][s]
                if direct[s]: z+=X@W[4][s]
                d=(sig(z)-Y)/F(n); e=np.outer(d,W[2][s]); e*=on; p2=2*pen[s]; G=[X.T@e+p2*W[0][s],e.sum(0),h.T@d+p2*W[2][s],d.sum(),(X.T@d+p2*W[4][s]) if direct[s] else None]
                for k in range(5):
                    if G[k] is None: continue
                    m,v=M[k][s],V[k][s]; m=F(.9)*m+F(.1)*G[k]; v=F(.999)*v+F(.001)*G[k]*G[k]; M[k][s],V[k][s]=m,v; W[k][s]=W[k][s]-F(lr[s]/c1)*m/(np.sqrt(v)/F(c2)+F(1e-8))
        L=np.full(S,np.inf); a=np.flatnonzero(live); L[a]=log_losses(np.stack([sig(out(xv,W,s)) for s in a],1),yv,dv); up=live&(L<best-1e-6); best[up]=L[up]; bad[up]=0; bad[live&~up]+=1
        for q,k in zip(keep,W): q[up]=k[up]
        live&=bad<patience
        if not live.any(): break
    return [np.stack([sig(out(X,keep,s)) for s in range(S)],1).astype(float) for X in (xv,xt)]
