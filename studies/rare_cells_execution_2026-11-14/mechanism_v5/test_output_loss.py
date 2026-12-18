import copy
import numpy as np
import pytest
import torch
from output_loss import objective,TiedAE,seed_all,capture,restore,one_epoch,squared_loss,objective_gradients


@pytest.mark.parametrize('m,c',[(0,0),(1,0),(0,1),(1,1)])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_explicit_loss_and_manual_gradients(m,c,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA not available')
    torch.manual_seed(3);x=torch.rand(7,11,dtype=torch.float64,device=device)
    W=torch.randn(3,11,dtype=torch.float64,requires_grad=True,device=device)
    b=torch.linspace(-3,3,11,dtype=torch.float64,requires_grad=True,device=device)
    mask=torch.zeros(11,dtype=torch.bool,device=device);mask[[1,4]]=True;r=torch.tensor([10.,.95/.995,.95/.995,1.,2.,.1,.7],dtype=torch.float64,device=device)
    z=x@W.T;a=z@W+b;pred=torch.relu(a)
    alpha=1+(r[:,None]-1)*(m*mask+c*(~mask))[None,:]
    loss=objective(pred,x,r,mask,m,c);wanted=(alpha*(pred-x).square()).mean()
    if m==c:assert torch.equal(loss,squared_loss(pred,x,r if m else None))
    torch.testing.assert_close(loss,wanted,rtol=1e-12,atol=1e-12)
    loss.backward();H=2*alpha*(pred-x)*(a>0)/(x.numel())
    torch.testing.assert_close(b.grad,H.sum(0),rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(W.grad,z.T@H+(H@W.T).T@x,rtol=1e-12,atol=1e-12)


def test_mean_one_columns():
    r=torch.full((20000,),.95/.995,dtype=torch.float64);r[:100]=10
    for m,c in [(0,0),(1,0),(0,1),(1,1)]:
        mask=torch.tensor([True,False,False]);a=1+(r[:,None]-1)*(m*mask+c*(~mask))[None,:]
        torch.testing.assert_close(a.mean(0),torch.ones(3,dtype=torch.float64),rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize('m,c',[(0,0),(1,0),(0,1),(1,1)])
def test_same_backend_resume(m,c,tmp_path):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    seed_all(4);x=torch.rand(17,11,device=device);r=torch.ones(17,device=device);r[:2]=3
    mask=torch.zeros(11,dtype=torch.bool,device=device);mask[[1,5]]=True
    model=TiedAE(11,3).to(device);opt=torch.optim.Adam(model.parameters(),lr=.001);rng=np.random.default_rng(77)
    one_epoch(model,opt,x,r,mask,m,c,rng,batch=6);state=capture(model,opt,rng,1)
    path=tmp_path/'trusted_fixture.pt';torch.save(state,path);state=torch.load(path,weights_only=False)
    expected_order=one_epoch(model,opt,x,r,mask,m,c,rng,batch=6);expected=copy.deepcopy(model.state_dict());expected_opt=copy.deepcopy(opt.state_dict())
    expected_rng=copy.deepcopy(rng.bit_generator.state);expected_torch=torch.get_rng_state();expected_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    new=TiedAE(11,3).to(device);oo=torch.optim.Adam(new.parameters(),lr=.001);rr=np.random.default_rng(99)
    restore(state,new,oo,rr);order=one_epoch(new,oo,x,r,mask,m,c,rr,batch=6)
    assert order==expected_order
    for k in expected:assert torch.equal(expected[k],new.state_dict()[k])
    for key,values in expected_opt['state'].items():
        for name,value in values.items():assert torch.equal(value,oo.state_dict()['state'][key][name])
    assert rr.bit_generator.state==expected_rng
    assert torch.equal(torch.get_rng_state(),expected_torch)
    for a,b in zip(expected_cuda,torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []):assert torch.equal(a,b)


def test_gradient_diagnostics_do_not_change_updates():
    device='cuda' if torch.cuda.is_available() else 'cpu';seed_all(6)
    x=torch.rand(17,11,device=device);r=torch.ones(17,device=device);r[:2]=3
    mask=torch.zeros(11,dtype=torch.bool,device=device);mask[:2]=True
    m=TiedAE(11,3).to(device);o=torch.optim.Adam(m.parameters());g=np.random.default_rng(8)
    initial=capture(m,o,g,0);one_epoch(m,o,x,r,mask,1,0,g,batch=6);expected=copy.deepcopy(m.state_dict())
    restore(initial,m,o,g);objective_gradients(m,x,r,mask,batch=6);one_epoch(m,o,x,r,mask,1,0,g,batch=6)
    for key in expected:assert torch.equal(expected[key],m.state_dict()[key])
