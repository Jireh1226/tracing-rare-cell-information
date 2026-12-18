from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# Synthetic only: does "a flexible regressor on PCA's eight scores" separate true packing from curved, low-dimensional data? Count of the 24 signals at least half recovered.
import numpy as np
from scipy.spatial import cKDTree
exec(open(ROOT/'analysis/synthetic_linear_readout.py').read().split('out={}')[0])
for kind in ['24 independent sparse (superposition)','8 sources x3 copies (no superposition)','one trajectory, 24 genes peak in turn','5 dense factors floored at zero']:
    L=[]
    for s in range(5):
        x=data(kind,s); tr,te=x[:20000],x[20000:]; W,b=train(tr,s); m=tr.mean(0); V=np.linalg.eigh(np.cov(tr.T))[1][:,-8:]; A,B=(tr-m)@V,(te-m)@V; net=r2(te,relu(relu(te@W.T)@W+b)); pca=r2(te,B@V.T+m); knn=r2(te,tr[cKDTree(A).query(B,k=20)[1]].mean(1)); h=r2(te,tr[cKDTree(relu(tr@W.T)).query(relu(te@W.T),k=20)[1]].mean(1))
        L.append([(net>=.5).sum(),(pca>=.5).sum(),(knn>=.5).sum(),(h>=.5).sum()])
    L=np.array(L).mean(0); print(f'{kind:42s} network output {L[0]:4.1f} | PCA {L[1]:4.1f} | flexible regressor on PCA scores {L[2]:4.1f} | flexible regressor on the network activations {L[3]:4.1f}   (of 24)')
