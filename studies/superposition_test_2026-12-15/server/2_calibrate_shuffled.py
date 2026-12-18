# Synthetic cells only. Two more checks on networks trained on each case:
#   shuffled cells: every program's scores are shuffled across cells on their own, so programs switch on independently. The network was not trained on these combinations.
#   same covariance, dense: the network is retrained on cells whose program scores are Gaussian with the same variance. No decoder of eight linear numbers can then total more than 8.
def make(kind,seed,n=26000,g=400):
    r=np.random.default_rng(seed+500); q=np.random.default_rng(seed+900); base=q.gamma(1.,.25,g); P=np.zeros((20,g))
    for k in range(20): ix=q.choice(g,40,replace=False); P[k,ix]=q.gamma(2.,.5,40)
    amp=lambda shape:r.uniform(.5,1.5,shape)
    if kind=='20 independent sparse programs': S=amp((n,20))*(r.random((n,20))<.05)
    elif kind=='20 cell types, one per cell': S=amp((n,20))*np.eye(20)[r.integers(0,20,n)]
    elif kind=='8 independent sparse programs': S=np.c_[amp((n,8))*(r.random((n,8))<.05),np.zeros((n,12))]
    elif kind=='20 dense programs, same variance': S=r.normal(size=(n,20))*np.sqrt(.05*(1+1/12)-.0025)+.05
    elif kind=='5 dense factors, floored': return relu(r.normal(size=(n,5))@q.normal(size=(5,g))/np.sqrt(5)-.5+.2*r.normal(size=(n,g)))
    elif kind=='one trajectory, genes peak in turn': t=r.random((n,1)); return relu(base+2*relu(1-np.abs(t-q.random((1,g)))/.08)+.2*r.normal(size=(n,g)))
    return relu(base+S@P+.2*r.normal(size=(n,g)))
KINDS=['20 independent sparse programs','20 cell types, one per cell','8 independent sparse programs','20 dense programs, same variance','5 dense factors, floored','one trajectory, genes peak in turn']
def shuffled(S,seed): r=np.random.default_rng(seed); return np.stack([S[r.permutation(len(S)),k] for k in range(S.shape[1])],1)
def rebuild(X,S,new,A,floor): Y=X+(new-S)@A.T; return relu(Y) if floor else Y
def job(a):
    kind,s=a; X=make(kind,s); T,E=X[:20000],X[20000:]; m,U,A=programs(T); ST,SE=(T-m)@U,(E-m)@U; W,b=train(T,s); P,c=pca(T); out=dict(kind=kind,seed=s)
    out['natural']=[v.tolist() for v in count(E,W,b,m,U)]
    for floor in [False,True]:
        n=shuffled(SE,s+1); Y=rebuild(E,SE,n,A,floor); tag='floored' if floor else 'raw'
        out['shuffled_'+tag]=[v.tolist() for v in count(Y,W,b,m,U,n)]; out['pca_shuffled_'+tag]=[v.tolist() for v in count(Y,P,c,m,U,n)]
        nT=shuffled(ST,s+2); W2,b2=train(rebuild(T,ST,nT,A,floor),s); out['retrained_shuffled_'+tag]=[v.tolist() for v in count(Y,W2,b2,m,U,n)]
        r=np.random.default_rng(s+3); gT=r.normal(size=ST.shape)*ST.std(0)+ST.mean(0); gE=r.normal(size=SE.shape)*SE.std(0)+SE.mean(0); W3,b3=train(rebuild(T,ST,gT,A,floor),s); out['retrained_dense_'+tag]=[v.tolist() for v in count(rebuild(E,SE,gE,A,floor),W3,b3,m,U,gE)]
    return out
if __name__=='__main__':
    t0=time.time()
    with mp.get_context('fork').Pool(15) as pool: out=pool.map(job,[(k,s) for k in KINDS for s in range(5)],chunksize=1)
    print(round(time.time()-t0),'s',file=sys.stderr); json.dump(out,sys.stdout)
