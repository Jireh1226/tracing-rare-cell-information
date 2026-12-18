# The study's training recipe (tied weights, ReLU output, mean squared error, Adam 0.001, batches of 512, same starting weights and batch order),
# written with in-place arithmetic on 64 cells at a time so that many fits can share one machine. Same gradients as study_core.py up to rounding.
import numpy as np
def train(X,W,b,seed,epochs,wt=None,hidden=False,relu_output=True,after=None,lr=.001,batch=512,piece=64,F=np.float32):
    "after(epoch,W,b) is called at epoch 0 and after every epoch."
    X=np.ascontiguousarray(X,dtype=F); n,g=X.shape; d=len(W); W,b=W.astype(F).copy(),b.astype(F).copy(); rng=np.random.default_rng(seed+70000); xb,P,R=[np.empty((piece,g),F) for _ in range(3)]; gW,gb=np.zeros_like(W),np.zeros_like(b); mW,vW,mb,vb=[np.zeros_like(q) for q in (W,W,b,b)]; tW,tb=np.zeros_like(W),np.zeros_like(b); t=0
    if after: after(0,W,b)
    for ep in range(1,epochs+1):
        o=rng.permutation(n)
        for s in range(0,n,batch):
            ix=o[s:s+batch]; gW[:]=0; gb[:]=0; c=F(2/(len(ix)*g))
            for j in range(0,len(ix),piece):
                r=ix[j:j+piece]; k=len(r); x,p,e=xb[:k],P[:k],R[:k]; np.take(X,r,axis=0,out=x); z=x@W.T
                if hidden: on=z>0; z=z*on
                np.matmul(z,W,out=p); p+=b
                if relu_output: np.maximum(p,0,out=p)
                np.subtract(p,x,out=e)
                if relu_output: e*=(p>0)
                e*=c if wt is None else (c*wt[r])[:,None].astype(F)
                gb+=e.sum(0); gW+=z.T@e; q=e@W.T
                if hidden: q*=on
                gW+=q.T@x
            t+=1; a1,a2=lr/(1-.9**t),(1-.999**t)**.5
            for w,m,v,G,T in ((W,mW,vW,gW,tW),(b,mb,vb,gb,tb)):
                m*=F(.9); np.multiply(G,F(.1),out=T); m+=T; v*=F(.999); np.multiply(G,G,out=T); T*=F(.001); v+=T; np.sqrt(v,out=T); T/=F(a2); T+=F(1e-8); np.divide(m,T,out=T); T*=F(a1); w-=T
        if after: after(ep,W,b)
    return W,b
def mse(X,W,b,hidden=False,relu_output=True,piece=64):
    "Mean squared error over cells and genes."
    t=0.; P=np.empty((piece,X.shape[1]),np.float32)
    for j in range(0,len(X),piece):
        x=X[j:j+piece]; p=P[:len(x)]; z=x@W.T
        if hidden: z=np.maximum(z,0)
        np.matmul(z,W,out=p); p+=b
        if relu_output: np.maximum(p,0,out=p)
        p-=x; t+=float(np.einsum('ij,ij->',p,p,dtype=np.float64))
    return t/(len(X)*X.shape[1])
