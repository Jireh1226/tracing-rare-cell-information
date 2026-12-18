"""Training-only implementation check after the first tied replay failed; no held-out scoring."""
import numpy as np
import torch
from followup_common import HERE,DIM,load_context,new_train,write_json,log,utc
from train_untied import idle_gpu

idle_gpu();ctx=load_context('Vd2',0)
from s2_rarity_grid import train_relu
p=ctx['source'](0)/'models_A.npz'
with np.load(p) as a:
    comp=a['components'];mu=a['mean'].astype(float);weights=a['weights'].astype(float);ids=a['cell_id'];stored=a['W_50']
ci={c:i for i,c in enumerate(ctx['meta']['cell_id'])}
ix=np.array([ci[c] for c in ids]);x=ctx['x'][ix]
old=comp.astype(float)[:50];new=comp.copy()[:50].astype(float)
print('LAYOUT raw',comp.flags.c_contiguous,comp.flags.f_contiguous,comp.strides,flush=True)
print('LAYOUT old',old.flags.c_contiguous,old.flags.f_contiguous,old.strides,flush=True)
print('LAYOUT new',new.flags.c_contiguous,new.flags.f_contiguous,new.strides,flush=True)
print('INITIAL_B_MAX_DIFF',np.max(np.abs((mu-old.T@(old@mu))-(mu-new.T@(new@mu)))),flush=True)
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
results={}
for layout,w0 in [('old',old),('new',new)]:
    a=train_relu(x,w0,mu,weights,0,1,{1})[1]
    b,bi=new_train(x,w0,mu,weights,0,1,True,'cuda',False)
    results[layout]={'max_W_difference_old_vs_new_training':float(np.max(np.abs(a[0]-b['encoder']))),
                     'max_b_difference_old_vs_new_training':float(np.max(np.abs(a[1]-b['bias'])))}
    print('ONE_EPOCH',layout,results[layout],flush=True)
a=train_relu(x,old,mu,weights,0,400,{400})[400]
results['original_function_original_layout_vs_saved']={'W':float(np.max(np.abs(a[0]-stored)))}
print('FULL_REPLAY',results['original_function_original_layout_vs_saved'],flush=True)
write_json(HERE/'results/REPLAY_DIAGNOSIS.json',{'utc':utc(),'results':results,'scope':'fitting cells only; no untied biological outcome scored'})
log('replay_diagnosis',results=results)
