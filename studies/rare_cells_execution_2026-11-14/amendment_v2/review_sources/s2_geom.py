# Read-only reviewer recalculation of geometry from saved W. Writes nothing.
import json, glob, os, collections
import numpy as np
from scipy.stats import t
def ci(v):
    v=np.asarray(v,float); h=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)); return v.mean(),v.mean()-h,v.mean()+h
panels={f:json.load(open(f'data/processed/fold_{f}/manifest.json'))['panel_local'] for f in range(3)}
def metrics(W,S,B):
    W=W.astype(np.float64); d,G=W.shape
    n2=(W*W).sum(0); M=W@W.T
    den=np.einsum('ij,ij->j',W,M@W); D=n2**2/den
    ev=np.linalg.eigvalsh(M)[::-1]
    Minv=np.linalg.inv(M); lev=np.einsum('ij,ij->j',W,Minv@W)
    gram=W[:,S].T@W  # |S| x G
    g2=gram**2
    self_=n2[S]**2
    maskS=np.zeros(G,bool); maskS[S]=True; maskB=np.zeros(G,bool); maskB[B]=True
    fromS=g2[:,maskS].sum(1)-self_; fromB=g2[:,maskB].sum(1); rest=g2[:,~(maskS|maskB)].sum(1)
    tot=g2.sum(1)
    Dres=self_/(g2[:,maskS].sum(1))
    U=W/np.sqrt(n2); cosS=(U[:,S].T@U)**2
    Dcos=1/cosS.sum(1)
    Sm=np.array(S)
    offc=(U[:,S].T@U[:,S]); mc=(offc.sum()-len(S))/(len(S)*(len(S)-1))
    return dict(A=D[S].mean(), sumD=D.sum(), Alev=lev[S].mean(), levB=lev[B].mean(), AB=D[B].mean(),
        cond=ev[0]/ev[-1], ev1share=ev[0]/ev.sum(), pr=ev.sum()**2/(ev**2).sum(),
        normS=np.sqrt(n2[S]).mean(), normMed=np.median(np.sqrt(n2)), frobS=n2[S].sum()/n2.sum(),
        shareSelf=(self_/tot).mean(), shareS=(fromS/tot).mean(), shareB=(fromB/tot).mean(), shareRest=(rest/tot).mean(),
        Dres=Dres.mean(), Dcos=Dcos.mean(), meancosS=mc, frob=n2.sum())
res={}
for dpath in sorted(glob.glob('results/main_fits_v1/f*_s*_d*_*')):
    name=os.path.basename(dpath); f,s,w,c,m=name.split('_'); f=int(f[1:]); s=int(s[1:]); w=int(w[1:])
    S=panels[f]['cDC2']; B=panels[f]['Pre-cDC']
    for ck in ['selected','checkpoint_0400','checkpoint_0200']:
        W=np.load(f'{dpath}/{ck}.npz')['W']
        res[(m,w,c,f,s,ck)]=metrics(W,S,B)
    if m=='linear':
        W=np.load(f'{dpath}/pca_reference.npz')['W']
        res[('pca',w,c,f,s,'selected')]=metrics(W,S,B)
keys=['A','sumD','Alev','levB','AB','cond','ev1share','pr','normS','normMed','frobS','frob','shareSelf','shareS','shareB','shareRest','Dres','Dcos','meancosS']
print('LEVELS (mean over folds x seeds)')
for m,w in [('relu',8),('linear',8),('pca',8),('relu',128)]:
    for ck in (['selected','checkpoint_0400'] if m!='pca' else ['selected']):
        for c in ['high','low','weighted']:
            vals={k:np.mean([res[(m,w,c,f,s,ck)][k] for f in range(3) for s in range(5)]) for k in keys}
            print(m,w,ck,c,' '.join('%s=%.4g'%(k,vals[k]) for k in keys))
print('\nCONTRASTS: per-seed fold-averaged, mean [95% CI], and as % of high/low level')
for m,w in [('relu',8),('linear',8),('pca',8),('relu',128)]:
    for ck in (['selected','checkpoint_0400','checkpoint_0200'] if m!='pca' else ['selected']):
        for k in ['A','Alev','Dres','Dcos','frobS','meancosS','AB','levB']:
            for nm,(a,b) in {'C_A(low-high)':('low','high'),'C_w(wtd-low)':('weighted','low')}.items():
                v=[np.mean([res[(m,w,a,f,s,ck)][k]-res[(m,w,b,f,s,ck)][k] for f in range(3)]) for s in range(5)]
                base=np.mean([res[(m,w,b,f,s,ck)][k] for f in range(3) for s in range(5)])
                mm,l,h=ci(v)
                print('%s d%d %s %-8s %-14s %+.5f [%+.5f,%+.5f]  = %+.1f%% [%+.1f%%,%+.1f%%]'%(m,w,ck[-8:],k,nm,mm,l,h,100*mm/base,100*l/base,100*h/base))
