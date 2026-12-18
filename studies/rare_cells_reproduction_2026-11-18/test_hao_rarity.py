"""Small deterministic tests before any biological model is fitted."""
import numpy as np
import torch
from run_hao_rarity import quotas,nested_draw,weights,geometry,digest_state
from benchmark_hao_ae import TiedAE

def main():
    for n in range(19):
        q=quotas([1,3,4,10],n)
        assert q.sum()==n and np.all(q<=[1,3,4,10])
    rows=np.arange(100);strata=np.repeat(['a','b','c','d'],25)
    big,small=nested_draw(rows,strata,40,8,np.random.default_rng(1))
    assert len(big)==40 and len(small)==8 and set(small)<=set(big)
    labels=np.array(['gdT']*50+['other']*9950)
    w=weights(labels,'weighted')
    assert np.isclose(w.mean(),1) and np.isclose(w[:50].sum()/w.sum(),.05)
    rng=np.random.default_rng(8);ww=rng.normal(size=(3,7));ww[:,-1]=0
    g=geometry(ww);gram=ww.T@ww
    direct=np.divide(np.diag(gram)**2,(gram**2).sum(0),out=np.zeros(7),where=(gram**2).sum(0)>0)
    np.testing.assert_allclose(g['D'],direct,atol=1e-12)
    assert np.isclose(g['leverage'].sum(),3) and g['D'][-1]==0
    xx=rng.uniform(size=(12,7));bb=rng.normal(size=7)
    j=2;pre=(xx@ww.T)@ww+bb;own=xx[:,j]*np.sum(ww[:,j]**2)
    remove=xx.copy();remove[:,j]=0
    np.testing.assert_allclose(pre[:,j]-own,((remove@ww.T)@ww+bb)[:,j],atol=1e-12)
    only=np.zeros_like(xx);only[:,j]=xx[:,j]
    np.testing.assert_allclose(own+bb[j],((only@ww.T)@ww+bb)[:,j],atol=1e-12)
    torch.manual_seed(3);a=TiedAE(7,3);torch.manual_seed(3);b=TiedAE(7,3)
    assert digest_state(a.state_dict())==digest_state(b.state_dict())
    print('PASSED: quotas, nesting, exact weight share, D/leverage, component algebra, paired initialization')

if __name__=='__main__':main()
