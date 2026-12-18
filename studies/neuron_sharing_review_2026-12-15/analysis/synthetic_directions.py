from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# Synthetic only: what directions look like when a network does use superposition, and when it does not. Same eight-neuron network as the study.
import numpy as np
exec(open(ROOT/'analysis/synthetic_linear_readout.py').read().split('out={}')[0])
unit=lambda M:M/np.maximum(np.linalg.norm(M,axis=0),1e-12)
for kind in ['24 independent sparse (superposition)','8 sources x3 copies (no superposition)']:
    L=[]
    for s in range(5):
        x=data(kind,s); tr,te=x[:20000],x[20000:]; W,b=train(tr,s); C=np.cov(tr.T); val,V=np.linalg.eigh(C); V=V[:,-8:]; Q=np.linalg.qr(W.T)[0]; i,j=np.triu_indices(24,1); c=(unit(W).T@unit(W))[i,j]; r=np.corrcoef(tr.T)[i,j]; p=(unit(V.T).T@unit(V.T))[i,j]
        ang=np.degrees(np.arccos(np.clip(np.abs(c),0,1))); net=r2(te,relu(relu(te@W.T)@W+b)); P=(te-tr.mean(0))@V@V.T+tr.mean(0); pca=r2(te,P)
        own,false,raw=[],[],[]
        for k in range(24):
            e=np.zeros(24); e[k]=1; pre=relu(W@e)@W+b; y=relu(pre); o=np.delete(y,[q for q in range(24) if (q//3==k//3 if 'copies' in kind else q==k)]); u=np.delete(pre-b,[q for q in range(24) if (q//3==k//3 if 'copies' in kind else q==k)]); own.append(y[k]); false.append(o.max()); raw.append(np.abs(u).max())
        L.append([(net>=.5).sum(),(pca>=.5).sum(),np.sqrt(np.mean(c*c)),(np.abs(c)>.7).sum(),r[np.abs(c)>.7].mean() if (np.abs(c)>.7).any() else np.nan,np.abs(c).max(),np.sqrt(np.mean(c[np.abs(r)<.05]**2)),np.mean(own),np.mean(raw),np.mean(false),np.median(b),np.square(Q.T@V).sum()/8,np.corrcoef(c,p)[0,1],np.median(ang)])
    L=np.array(L); n=['signals recovered by the network','signals recovered by PCA','typical (rms) cosine between two directions','pairs with |cosine| above 0.7','mean correlation of those pairs','largest |cosine|','rms cosine, unrelated pairs','one signal on at 1.0: its own output','   largest interference on an unrelated output before bias and ReLU','   largest false output after bias and ReLU','median bias','share of the network space that is PCA space','cosines, network versus PCA: correlation','median angle between two directions (degrees)']
    print('=====',kind)
    for k,t in enumerate(n): print(f'{t:70s} {np.nanmean(L[:,k]):7.3f}   by seed',np.round(L[:,k],3))
r=np.random.default_rng(0)
for d in [8,50,128]:
    A=unit(r.normal(size=(d,4000))); c=(A.T@A)[np.triu_indices(4000,1)]; print(f'random directions in {d} dimensions: typical (rms) cosine {np.sqrt(np.mean(c*c)):.3f}, i.e. 1/sqrt(d) = {1/np.sqrt(d):.3f}')
