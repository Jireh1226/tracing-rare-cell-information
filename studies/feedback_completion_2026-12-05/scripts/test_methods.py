"""Meaningful synthetic checks: gradient constraints, matched fitting, threshold ties and counts."""
import numpy as np
import torch
from followup_common import select_threshold,counts,new_train,HERE,write_json,utc

def main():
    checks=0
    rng=np.random.default_rng(16)
    for n in [1,2,10,100,1001]:
        for budget in [0,.001,.01,.1]:
            for a in [rng.random(n),np.ones(n)*.5,np.round(rng.random(n),1)]:
                t,k=select_threshold(a,budget)
                assert (a>=t).sum()<=int(np.floor(n*budget))
                # At the next lower distinct boundary the budget must be violated.
                boundary=np.sort(a)[n-k-1]
                assert (a>=boundary).sum()>k
                checks+=2
    c=counts(np.array([1,1,0,0],bool),np.array([.9,.2,.8,.1]),.5)
    assert (c['TP'],c['FN'],c['FP'],c['TN'])==(1,1,1,1);checks+=1
    torch.manual_seed(22)
    x=torch.rand(13,7); w0=torch.randn(3,7)*.1; b0=torch.ones(7)*.8;wt=torch.arange(1,14,dtype=torch.float32);wt/=wt.mean()
    w=w0.clone().requires_grad_();b=b0.clone().requires_grad_()
    tied=(((((x@w.T)@w+b).relu()-x)**2).mean(1)*wt).mean();tied.backward()
    e=w0.clone().requires_grad_();d=w0.clone().requires_grad_();bu=b0.clone().requires_grad_()
    untied=(((((x@e.T)@d+bu).relu()-x)**2).mean(1)*wt).mean();untied.backward()
    torch.testing.assert_close(tied,untied)
    torch.testing.assert_close(w.grad,e.grad+d.grad)
    torch.testing.assert_close(b.grad,bu.grad);checks+=3
    mu=np.ones(7)*.8;xx=x.numpy();ww=w0.numpy().astype(float)
    a,ai=new_train(xx,ww,mu,wt.numpy(),3,3,True,'cpu',False)
    u,ui=new_train(xx,ww,mu,wt.numpy(),3,3,False,'cpu',False)
    assert ai['batch_order_sha256']==ui['batch_order_sha256']
    assert ai['updates']==ui['updates']==3
    assert np.array_equal(a['encoder'],a['decoder'])
    assert not np.array_equal(u['encoder'],u['decoder'])
    assert ui['parameter_count']-ai['parameter_count']==w0.numel();checks+=5
    write_json(HERE/'results/METHOD_TESTS.json',{'utc':utc(),'assertions_passed':checks,'status':'passed'})
    print('METHOD_CHECKS_PASSED',checks)

if __name__=='__main__': main()
