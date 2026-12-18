"""Fixed-step weighting control, using the already recorded low-share samples."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import json
import time
import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits
from benchmark_hao_ae import TiedAE
from run_hao_rarity import load_fold,diagnostics,digest_state
from run_hao_readouts import save,digest

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'output/hao';BASE=DATA/'rarity_mechanism';OUT=DATA/'matched_steps'

def run(fold):
    out=OUT/f'fold{fold}';out.mkdir(parents=True,exist_ok=False)
    save(out/'LOCK.json',{'utc':datetime.now(timezone.utc).isoformat(),
        'hashes':{p.name:digest(p) for p in [Path(__file__),ROOT/'MATCHED_STEPS_PROTOCOL.md',ROOT/'run_hao_rarity.py',ROOT/'benchmark_hao_ae.py']}})
    meta,ix,genes=load_fold(fold);ci={c:i for i,c in enumerate(meta['cell_id'])}
    x=sparse.load_npz(DATA/'log_tcells.npz')[:,genes];test=ix['test_cells'];xt=x[test].toarray()
    selection=json.loads((BASE/f'fold{fold}/relu_0_high/selection.json').read_text());rate=selection['trials'][selection['best']]['rate']
    records=[]
    for seed in range(3):
        high=np.load(BASE/f'fold{fold}/sample_{seed}_high.npz');hi=np.array([ci[c] for c in high['cell_id']]);mu=np.asarray(x[hi].mean(0)).ravel()
        for cond in ['low','weighted']:
            unit=out/f'{seed}_{cond}';unit.mkdir()
            sample=np.load(BASE/f'fold{fold}/sample_{seed}_{cond}.npz');idx=np.array([ci[c] for c in sample['cell_id']])
            a=torch.as_tensor(x[idx].toarray(),device='cuda');weights=torch.as_tensor(sample['weights'],device='cuda')
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=TiedAE(len(genes),50).cuda()
            init=digest_state(model.state_dict());perm_hash=hashlib.sha256();history=[];checkpoints={};start=time.monotonic()
            opt=torch.optim.Adam(model.parameters(),lr=rate)
            for epoch in range(1,801):
                if epoch in [201,401]:
                    for group in opt.param_groups:group['lr']/=2
                perm=torch.randperm(len(a),device='cuda');perm_hash.update(perm.cpu().numpy().tobytes());total=0.
                for batch in perm.split(1024):
                    opt.zero_grad(set_to_none=True);loss=(((model(a[batch])-a[batch])**2).mean(1)*weights[batch]).mean()
                    assert torch.isfinite(loss);loss.backward();opt.step();total+=float(loss.item())*len(batch)
                if epoch%100==0:history.append({'epoch':epoch,'training_objective':total/len(a),'rate':opt.param_groups[0]['lr']})
                if epoch in [100,400,800]:checkpoints[epoch]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            training_seconds=time.monotonic()-start
            for epoch,state in checkpoints.items():
                torch.save(state,unit/f'epoch{epoch}.pt')
                geo,metrics,pred=diagnostics(state['W'].numpy(),state['b'].numpy(),xt,test,genes,meta,mu,True)
                np.savez_compressed(unit/f'geometry{epoch}.npz',gene_id=meta['gene_id'][genes],gene_symbol=meta['gene_symbol'][genes],**geo)
                save(unit/f'metrics{epoch}.json',metrics);np.savez_compressed(unit/f'markers{epoch}.npz',**pred)
            receipt={'fold':fold,'seed':seed,'condition':cond,'rate':rate,'initialization_hash':init,
                'permutation_hash':perm_hash.hexdigest(),'history':history,'training_seconds':training_seconds,
                'sample_hash':digest(BASE/f'fold{fold}/sample_{seed}_{cond}.npz')}
            save(unit/'DONE.json',receipt);records.append(receipt)
            print('MATCHED_STEPS_DONE',fold,seed,cond,round(training_seconds,1),flush=True)
            del a,weights,model,checkpoints
    save(out/'RESULTS.json',records)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folds',nargs='+',type=int,required=True);p.add_argument('--wait',action='store_true');args=p.parse_args()
    if args.wait:
        deadline=time.monotonic()+12*3600
        while not all((BASE/f'fold{f}/RESULTS.json').exists() for f in args.folds):
            if time.monotonic()>deadline:raise TimeoutError('Upstream fits incomplete')
            time.sleep(20)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    with threadpool_limits(4):
        for f in args.folds:run(f)
