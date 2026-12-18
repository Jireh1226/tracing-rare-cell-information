from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# Synthetic only: own-measurement test. Remove an input's own value (set to its mean) and ask whether the network still predicts it from the others.
import numpy as np
exec(open(ROOT/'analysis/synthetic_linear_readout.py').read().split('out={}')[0])
for kind in ['24 independent sparse (superposition)','8 sources x3 copies (no superposition)','5 dense factors floored at zero','one trajectory, 24 genes peak in turn']:
    L=[]
    for s in range(5):
        x=data(kind,s); tr,te=x[:20000],x[20000:]; W,b=train(tr,s); mu=tr.mean(0); P=te@W.T; base=W@mu; F,Q,O=[],[],[]
        for j in range(24):
            w=W[:,j]; y=te[:,j]; e=y-mu[j]; g=lambda A:1-np.square(relu(relu(A)@w+b[j])-y).mean()/y.var()
            F.append(g(P)); Q.append(g(P-np.outer(e,w))); O.append(g(base+np.outer(e,w)))
        L.append([np.mean(F),np.mean(Q),np.mean(O),np.median(np.square(W).sum(0))])
    L=np.array(L).mean(0); print(f"{kind:42s} intact R2 {L[0]:.3f} | own value removed {L[1]:.3f} | only its own value kept {L[2]:.3f} | median squared weight length {L[3]:.2f}",flush=True)
