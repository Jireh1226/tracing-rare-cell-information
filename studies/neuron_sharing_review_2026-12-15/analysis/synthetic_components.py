from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# Synthetic only: the same count of uncorrelated patterns for networks whose answer is known. Any linear readout of eight numbers can total at most 8.
import numpy as np
exec(open(ROOT/'analysis/synthetic_linear_readout.py').read().split('out={}')[0])
def corr2(A,F): A=A-A.mean(0); s=np.linalg.norm(A,axis=0); return np.square((A*F).sum(0)/np.where(s>1e-12,s,np.inf))
for kind in ['24 independent sparse (superposition)','8 sources x3 copies (no superposition)','one trajectory, 24 genes peak in turn','5 dense factors floored at zero']:
    L=[]
    for s in range(5):
        x=data(kind,s); tr,te=x[:20000],x[20000:]; W,b=train(tr,s); Z=te-te.mean(0); val,V=np.linalg.eigh(Z.T@Z); k=val>1e-8*val.max(); val,V=val[k][::-1],V[:,k][:,::-1]; F=Z@V/np.sqrt(val); H=relu(te@W.T); Q=np.linalg.qr(np.c_[np.ones(len(H)),H])[0][:,1:]
        L.append([corr2(relu(H@W+b)@V,F).sum(),np.square(Q.T@F).sum(),k.sum()])
    L=np.array(L); print(f'{kind:42s} patterns carried by the network output {L[:,0].mean():5.1f} (by seed {np.round(L[:,0],1)}) | by the best linear readout {L[:,1].mean():4.1f} | patterns in the data {L[:,2].mean():.0f}')
