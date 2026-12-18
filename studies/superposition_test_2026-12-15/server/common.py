# Shared pieces: the study's training recipe, gene programs, the count, and the switch test. Sent to the server together with each script.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import json, time, warnings, multiprocessing as mp
from pathlib import Path
import numpy as np, torch
from scipy.linalg import eigh
from sklearn.decomposition import FastICA
warnings.filterwarnings('ignore'); torch.set_num_threads(1)
sys.path.insert(0,str(Path('scripts').resolve()))
from study_core import TiedAE, seed_all, squared_loss
relu=lambda v:np.maximum(v,0); K=20; D_=8

def train(x,seed,epochs=100,relu_output=True,width=D_,wt=None):
    "Same recipe as the study: tied weights, Adam 0.001, batches of 512, 100 epochs, same starting weights and batch order for a seed."
    x=torch.tensor(x,dtype=torch.float32); seed_all(seed); model=TiedAE(x.shape[1],width,relu_output); opt=torch.optim.Adam(model.parameters(),lr=.001); rng=np.random.default_rng(seed+70000)
    wt=None if wt is None else torch.tensor(wt,dtype=torch.float32)
    for _ in range(epochs):
        order=rng.permutation(len(x))
        for j in range(0,len(x),512):
            ix=torch.as_tensor(order[j:j+512]); xb=x[ix]; opt.zero_grad(set_to_none=True); loss=squared_loss(model(xb),xb,None if wt is None else wt[ix]); loss.backward(); opt.step()
    return model.W.detach().numpy().astype(float),model.b.detach().numpy().astype(float)

def programs(T,k=K,seed=0):
    "Independent components of the cells in T. U reads a score from a cell, A is the gene profile, and U'A is the identity. Scores have variance one and are uncorrelated in T."
    m=T.mean(0); Z=T-m; g=T.shape[1]; val,V=eigh(Z.T@Z/len(Z),subset_by_index=[g-k,g-1]); val,V=val[::-1],V[:,::-1]
    ica=FastICA(n_components=k,whiten=False,random_state=seed,max_iter=2000,tol=1e-5); S=ica.fit_transform(Z@V/np.sqrt(val)); R=ica.components_.T; sd=S.std(0); sign=np.sign(((S/sd)**3).mean(0))
    U=(V/np.sqrt(val))@R/sd*sign; A=(V*np.sqrt(val))@np.linalg.pinv(R).T*sd*sign
    return m,U,A

def white(Q):
    "Scores made exactly uncorrelated, so that the R2 values of any linear readout of eight numbers total at most 8."
    Q=Q-Q.mean(0); e,E=np.linalg.eigh(Q.T@Q/len(Q)); G=E/np.sqrt(e)@E.T; return Q@G,G

def corr2(A,F):
    A=A-A.mean(0); s=np.linalg.norm(A,axis=0); return np.square((A*F).sum(0)/np.where(s>1e-12,s,np.inf))/len(F)

def count(X,W,b,m,U,S=None,act=lambda v:v,out=relu):
    "R2 of each program read from the ReLU output, and from the best linear readout of the eight activations. S holds the true scores when they are known."
    F,G=white((X-m)@U if S is None else S); B=U@G; H=act(X@W.T); Q=np.linalg.qr(np.c_[np.ones(len(H)),H])[0][:,1:]
    return corr2((out(H@W+b)-m)@B,F),np.square(Q.T@F).sum(0)/len(F)

def levels(S):
    "Typical off score and the step from off to on, for each program. On means more than two standard deviations above the mean."
    off=np.array([S[S[:,k]<=2,k].mean() for k in range(S.shape[1])]); on=np.array([S[S[:,k]>2,k].mean() if (S[:,k]>2).any() else S[:,k].max() for k in range(S.shape[1])]); return off,on-off

def switch(X,W,b,m,U,A,off,step,n=400,out=relu):
    """Switch one program on at a time in real backgrounds with all programs off. Returns the mean response matrix (row: program read, column: program switched on,
    1 = the full step) and the squared error of each column. For any linear eight-number model the score K - sum(errors) is at most 8 (Eckart-Young)."""
    X=X[:n]; base=X-((X-m)@U-off)@A.T; read=lambda Z:(out(Z@W.T@W+b)-m)@U/step; y0=read(base); k=A.shape[1]; M=np.zeros((k,k)); e=np.zeros(k)
    for j in range(k):
        o=read(base+step[j]*A[:,j])-y0; M[:,j]=o.mean(0); t=np.zeros(k); t[j]=1; e[j]=np.square(o-t).sum(1).mean()
    return M,e

def pca(T):
    mu=T.mean(0); Z=T-mu; g=T.shape[1]; P=eigh(Z.T@Z/len(Z),subset_by_index=[g-D_,g-1])[1].T; return P,mu-(mu@P.T)@P
