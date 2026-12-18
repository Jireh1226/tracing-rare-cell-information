# Synthetic cells only. The right answer is known for each case, so this shows whether the count and the switch test give it.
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
def job(a):
    kind,s=a; X=make(kind,s); T,E=X[:20000],X[20000:]; m,U,A=programs(T); S=(T-m)@U; off,step=levels(S); W,b=train(T,s); own,lin=count(E,W,b,m,U); M,e=switch(E,W,b,m,U,A,off,step); P,c=pca(T); po,pl=count(E,P,c,m,U); Mp,ep=switch(E,P,c,m,U,A,off,step,out=lambda v:v); Mf,ef=switch(E,P,c,m,U,A,off,step)
    return dict(kind=kind,seed=s,own=own.tolist(),linear=lin.tolist(),switch=M.tolist(),switch_error=e.tolist(),pca_own=po.tolist(),pca_switch_error=ep.tolist(),pca_floor_switch_error=ef.tolist())
if __name__=='__main__':
    t0=time.time()
    with mp.get_context('fork').Pool(15) as pool: out=pool.map(job,[(k,s) for k in KINDS for s in range(5)],chunksize=1)
    print(round(time.time()-t0),'s',file=sys.stderr); json.dump(out,sys.stdout)
