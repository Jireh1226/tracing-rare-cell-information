"""Float64 GPU implementation of sklearn's mean-loss L2 logistic objective."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import time
import numpy as np
import torch

def fit(x,y,c):
    assert x.dtype == torch.float64 and x.is_cuda
    target=torch.as_tensor(y,dtype=torch.float64,device=x.device)
    w=torch.zeros(x.shape[1],dtype=torch.float64,device=x.device,requires_grad=True)
    b=torch.zeros((),dtype=torch.float64,device=x.device,requires_grad=True)
    start=time.monotonic(); attempts=[]
    def closure():
        if w.grad is not None:w.grad.zero_()
        if b.grad is not None:b.grad.zero_()
        objective=torch.nn.functional.binary_cross_entropy_with_logits(x@w+b,target)+w.square().sum()/(2*c*len(x))
        objective.backward()
        return objective
    for limit in [1000,3000]:
        opt=torch.optim.LBFGS([w,b],max_iter=limit,tolerance_grad=1e-7,
                             tolerance_change=1e-12,history_size=50,line_search_fn='strong_wolfe')
        opt.step(closure)
        objective=float(closure().item())
        gradient=max(float(w.grad.abs().max()),float(b.grad.abs()))
        attempts.append({'limit':limit,'iterations':opt.state[w]['n_iter'],
                         'objective':objective,'gradient_inf':gradient})
        if gradient<=1e-6:break
    info={'C':c,'attempts':attempts,'converged':gradient<=1e-6,'seconds':time.monotonic()-start}
    return w.detach().cpu().numpy(),float(b.detach().cpu()),info

def test():
    from sklearn.linear_model import LogisticRegression
    from scipy.special import expit
    rng=np.random.default_rng(24)
    x=rng.normal(size=(800,30))
    y=rng.binomial(1,expit(x[:,:3].sum(1)-1))
    for c in [.001,.1,10.]:
        ref=LogisticRegression(C=c,tol=1e-10,max_iter=10000).fit(x,y)
        w,b,info=fit(torch.as_tensor(x,device='cuda'),y,c)
        delta=float(np.max(np.abs(expit(x@w+b)-ref.predict_proba(x)[:,1])))
        assert info['converged'] and delta<1e-4,(info,delta)
        print('MATCH',c,delta,info,flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    test()
