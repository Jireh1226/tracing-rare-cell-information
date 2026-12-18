"""Our existing SCA iteration with the separately audited v2 rank convention."""
import time
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sca_v2 import rank_statistics,neighborhood_logp,signed_surprisal,leading_vectors


def fit_sca(x,width,exponent,iterations=3,neighbors=5):
    wall,cpu=time.monotonic(),time.process_time();x=np.asarray(x,dtype=float)
    ranks,var=rank_statistics(x)
    loading,values,mean=leading_vectors(x,width,centered=True)
    embedding=(x-mean)@loading;history=[]
    for step in range(iterations):
        nn=NearestNeighbors(n_neighbors=neighbors+1,algorithm='brute',metric='euclidean',n_jobs=1)
        found=nn.fit(embedding).kneighbors(embedding,return_distance=False)
        hood=np.empty_like(found)
        for i,row in enumerate(found):
            other=row[row!=i][:neighbors]
            assert len(other)==neighbors
            hood[i]=np.r_[i,other]
        logp,signs=neighborhood_logp(ranks,var,hood)
        surprise=signed_surprisal(logp,signs,exponent)
        loading,values,_=leading_vectors(surprise,width)
        embedding=x@loading
        scale=max(float(values[0]),np.finfo(float).tiny)
        assert np.isfinite(loading).all() and np.isfinite(embedding).all()
        np.testing.assert_allclose(loading.T@loading,np.eye(width),atol=1e-8)
        assert np.min(values)>scale*max(x.shape)*np.finfo(float).eps
        assert np.all(np.var(embedding,axis=0)>1e-12)
        history.append(dict(iteration=step+1,eigenvalues=values.tolist(),
            positive_score_fraction=float(np.mean(surprise>0)),negative_score_fraction=float(np.mean(surprise<0)),
            embedding_variance=np.var(embedding,axis=0).tolist()))
    return loading,dict(width=width,exponent=exponent,history=history,iterations=iterations,
        neighbors_excluding_self=neighbors,cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
