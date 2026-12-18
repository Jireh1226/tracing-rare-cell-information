"""One unit, two matched conditions. Original data/models are read-only."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np
from followup_common import HERE,DIM,load_context,source_model,new_train,unit_name,sha,write_json,log,verify_frozen,utc

def idle_gpu():
    physical=os.environ.get('CUDA_VISIBLE_DEVICES','0')
    assert physical in ['0','1']
    uuid=subprocess.check_output(['nvidia-smi','-i',physical,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).strip()
    busy=[s for s in apps.splitlines() if s.split(',')[0].strip()==uuid and int(s.split(',')[1])!=os.getpid()]
    assert not busy, f'GPU {physical} is in use: {busy}'
    return {'physical_gpu':physical,'uuid':uuid,'observed_apps':apps,'utc':utc()}

def main(pop,fold,draw,replay):
    verify_frozen(); gpu=idle_gpu(); name=unit_name(pop,fold,draw)
    root=HERE/('controls' if replay else 'fits')/name
    if (root/'DONE.json').exists():
        print('ALREADY_DONE',root,flush=True);return
    ctx=load_context(pop,fold)
    ci={c:i for i,c in enumerate(ctx['meta']['cell_id'])}
    root.mkdir(parents=True,exist_ok=True)
    results=[]
    for condition in ctx['conditions']:
        out=root/f'{condition}.npz'; receipt=root/f'{condition}.json'
        if out.exists() and receipt.exists():
            info=json.loads(receipt.read_text());assert sha(out)==info['model_sha256'];results.append(info);continue
        assert not out.exists(),str(out)
        model,source=source_model(ctx,draw,condition)
        source_hash=sha(source)
        ix=np.array([ci[c] for c in model['cell_id']])
        assert np.all(np.isin(ix,ctx['ix']['training'])) and len(ix)==len(set(ix))
        assert np.array_equal(model['weighted_group'].astype(bool),ctx['labels'][ix])
        w0=model['components'].astype(np.float64)[:DIM];mu=model['mean'].astype(np.float64)
        weights=model['weights'].astype(np.float64); epochs=int(model['epochs'])
        assert epochs==round(11200000/len(ix)) and np.isclose(weights.mean(),1)
        log('fit_started',unit=name,condition=condition,replay=replay,source_sha256=source_hash)
        start=utc()
        fitted,info=new_train(ctx['x'][ix],w0,mu,weights,draw,epochs,replay,'cuda')
        info.update({'unit':name,'pop':pop,'fold':fold,'draw':draw,'condition':condition,'utc_started':start,'utc_finished':utc(),
                     'source_model':str(source),'source_sha256':source_hash,'gpu':gpu,'training_cells':len(ix),
                     'target_cells':int(model['weighted_group'].sum()),'loss_share':float(weights[model['weighted_group'].astype(bool)].sum()/weights.sum())})
        if replay:
            dw=float(np.max(np.abs(fitted['encoder']-model[f'W_{DIM}'])))
            db=float(np.max(np.abs(fitted['bias']-model[f'b_{DIM}'])))
            info['original_checkpoint_max_difference']={'W':dw,'b':db}
            assert dw<=1e-6 and db<=1e-6,(name,condition,dw,db)
        np.savez_compressed(out,**fitted,cell_id=model['cell_id'],weights=weights)
        info['model_sha256']=sha(out)
        assert sha(source)==source_hash
        write_json(receipt,info);results.append(info)
        log('fit_completed',unit=name,condition=condition,replay=replay,seconds=info['seconds'],output=str(out))
    if not replay and draw==0 and fold==0:
        for info in results:
            ctrl=HERE/'controls'/name/f"{info['condition']}.json"
            if ctrl.exists(): assert info['batch_order_sha256']==json.loads(ctrl.read_text())['batch_order_sha256']
    write_json(root/'DONE.json',{'unit':name,'replay':replay,'fits':results,'complete':True})
    print('DONE',name,'replay',replay,'seconds',round(sum(x['seconds'] for x in results)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('pop',choices=['Vd2','MAIT','cDC2']);p.add_argument('fold',type=int);p.add_argument('draw',type=int);p.add_argument('--replay',action='store_true')
    a=p.parse_args()
    try: main(a.pop,a.fold,a.draw,a.replay)
    except Exception as e:
        log('fit_failed',unit=unit_name(a.pop,a.fold,a.draw),replay=a.replay,error=repr(e));raise

