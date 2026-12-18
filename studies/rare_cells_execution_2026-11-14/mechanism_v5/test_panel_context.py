import numpy as np
from panel_context import blocks,affine_fit


def test_partition_sources():
    rng=np.random.default_rng(33);n=10000;a=rng.normal(size=n);b=rng.normal(size=n)
    Q=np.array([[1/np.sqrt(2),1/np.sqrt(2),0],[0,0,1.]])
    for y,expected in [(a,[1,0]),(b,[0,1]),(a+b,[.5,.5])]:
        x=np.column_stack([y,a,b]);parts=blocks(x[:,:2],Q[:,:2],x[:,2,None]*Q[:,2],0)
        np.testing.assert_allclose(parts['full'],x@Q.T,atol=1e-12)
        np.testing.assert_allclose(parts['all_context'],parts['panel_peers']+parts['outside_panel'],atol=1e-12)
        for mode,target in zip(['panel_peers','outside_panel'],expected):
            beta,ic,_=affine_fit(parts[mode][:5000],y[:5000,None])
            p=(parts[mode][5000:]@beta+ic).ravel()
            r2=1-np.var(y[5000:]-p)/np.var(y[5000:])
            assert abs(r2-target)<.025
