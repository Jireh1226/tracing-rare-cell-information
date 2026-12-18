"""Matched readouts and validation-only thresholds; writes new follow-up files only."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from followup_common import (HERE,FW,load_context,source_model,unit_name,fit_logistic,macro_ap,
                             threshold_metrics,write_json,log,sha,verify_frozen,utc)

def data(ctx):
    x,ix=ctx['x'],ctx['ix']
    xs={k:x[v].tocsc() for k,v in ix.items()}
    y={k:ctx['labels'][v].astype(int) for k,v in ix.items()}
    groups={k:ctx['groups'][v] for k,v in ix.items()}
    marker={k:np.asarray(a[:,ctx['markers']].toarray(),float) for k,a in xs.items()}
    return xs,y,groups,marker

def metrics(y,prob,groups):
    ap,per=macro_ap(y['test'],prob['test'],groups['test'])
    return {'AP':ap,'AP_by_group':per,
            'thresholds':threshold_metrics(y['validation'],prob['validation'],groups['validation'],y['test'],prob['test'],groups['test'])}

def save_predictions(path,ctx,y,groups,prob,clf,markers=None):
    out={**clf}
    for k in ['training','validation','test']:
        out[f'{k}_ids']=ctx['meta']['cell_id'][ctx['ix'][k]]
        out[f'{k}_target']=y[k];out[f'{k}_group']=groups[k];out[f'{k}_probability']=prob[k]
    if markers is not None: out.update(markers)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**out)
    return sha(path)

def reference(pop,fold):
    verify_frozen(); name=f'{pop}_fold{fold}'
    dest=HERE/'results/references'/f'{name}.json'
    if dest.exists(): print('REFERENCE_ALREADY_DONE',name,flush=True);return
    ctx=load_context(pop,fold);xs,y,g,marker=data(ctx)
    old=json.loads(ctx['reference'].read_text())
    value=old['all_genes'] if pop!='cDC2' else old
    c=value['selection']['C'];start=time.monotonic()
    log('reference_started',pop=pop,fold=fold,selected_C=c)
    z={k:a.toarray().astype(np.float64) for k,a in xs.items()}
    probabilities,selection,clf=fit_logistic(z,y,g,selected_c=c)
    result={'pop':pop,'fold':fold,'draw':None,'representation':'all_genes','condition':'all_genes','d':ctx['x'].shape[1],
            'selection':selection,**metrics(y,probabilities,g)}
    result['old_AP']=value['AP'];result['AP_replay_difference']=result['AP']-value['AP']
    assert abs(result['AP_replay_difference'])<1e-5,(name,result['AP'],value['AP'])
    assert abs(selection['validation_loss']-value['selection']['validation_loss'])<1e-5
    pp=HERE/'predictions/references'/f'{name}.npz'
    result['predictions']=str(pp.relative_to(HERE));result['prediction_sha256']=save_predictions(pp,ctx,y,g,probabilities,clf)
    result.update({'complete':True,'seconds':time.monotonic()-start,'utc':utc(),'old_reference_sha256':sha(ctx['reference'])})
    write_json(dest,result);log('reference_completed',pop=pop,fold=fold,seconds=result['seconds'],output=str(dest))
    print('REFERENCE_DONE',name,'AP',result['AP'],'seconds',round(result['seconds']),flush=True)

def marker_metrics(z,E,D,b,is_relu,marker,groups,y):
    from s1_marker_input import arrays,fit_ridge,dmse
    zs,yt,ym,ys=arrays(z,marker)
    coef,selection=fit_ridge(zs,yt,marker['validation'],groups['validation'],y['validation'].astype(bool),ym,ys)
    ridge=(zs['test']@coef)*ys+ym
    original=z['test']@D+b
    if is_relu: original=np.maximum(original,0)
    yy=marker['test'];gg=groups['test'];target=y['test'].astype(bool)
    def mse(a): return dmse(yy,a,gg,target)
    result={'decoder_marker_mse':mse(original),'ridge_marker_mse':mse(ridge),'ridge_clipped_marker_mse':mse(np.maximum(ridge,0)),
            'ridge_selection':selection,'by_group':{}}
    result['decoder_excess']=result['decoder_marker_mse']-result['ridge_marker_mse']
    for k in np.unique(gg):
        keep=(gg==k)&target;truth=yy[keep];pr=original[keep];rr=ridge[keep]
        result['by_group'][str(k)]={'n':int(keep.sum()),'decoder_mse':float(np.mean((pr-truth)**2)),
            'ridge_mse':float(np.mean((rr-truth)**2)), 'measured_mean':truth.mean(0).tolist(),
            'decoder_mean':pr.mean(0).tolist(),'ridge_mean':rr.mean(0).tolist(),
            'measured_variance':truth.var(0).tolist(),'decoder_variance':pr.var(0).tolist(),'ridge_variance':rr.var(0).tolist()}
    saved={'marker_measured':yy,'marker_decoder':original,'marker_ridge':ridge,'ridge_coef':coef,
           'ridge_target_mean':ym,'ridge_target_sd':ys}
    return result,saved

def unit(pop,fold,draw):
    verify_frozen();name=unit_name(pop,fold,draw);dest=HERE/'results/units'/f'{name}.json'
    if dest.exists(): print('UNIT_ALREADY_DONE',name,flush=True);return
    assert (HERE/'fits'/name/'DONE.json').exists(),name
    start=time.monotonic();ctx=load_context(pop,fold);xs,y,g,marker=data(ctx)
    old_path=ctx['source'](draw)/'eval/RESULTS.json'
    old_list=json.loads(old_path.read_text())
    old_records={(r['condition'],r['representation'],r['d']):r for r in old_list}
    jobs=[];original_hashes={str(old_path):sha(old_path)}
    conditions=list(ctx['conditions'])+(['N500W'] if pop!='cDC2' else [])
    for condition in conditions:
        mod,path=source_model(ctx,draw,condition);original_hashes[str(path)]=sha(path)
        dims=ctx['dims'] if condition==ctx['conditions'][0] else [50]
        for d in dims:
            comp=mod['components'].astype(float)[:d];mu=mod['mean'].astype(float)
            jobs.append((condition,'pca',d,comp,comp,mu-comp.T@(comp@mu),False,None))
            w=mod[f'W_{d}'].astype(float);b=mod[f'b_{d}'].astype(float)
            jobs.append((condition,'relu',d,w,w,b,True,None))
    for condition in ctx['conditions']:
        p=HERE/'fits'/name/f'{condition}.npz'
        with np.load(p) as a:
            jobs.append((condition,'untied',50,a['encoder'].astype(float),a['decoder'].astype(float),a['bias'].astype(float),True,sha(p)))
    result=[]
    for condition,representation,d,E,D,b,nonlinear,model_hash in jobs:
        key=f'{condition}_{representation}_d{d}'
        pp=HERE/'predictions'/name/f'{key}.npz'
        checkpoint=HERE/'results/partial'/name/f'{key}.json'
        if checkpoint.exists():
            record=json.loads(checkpoint.read_text());assert pp.exists() and sha(pp)==record['prediction_sha256'];result.append(record);continue
        t0=time.monotonic()
        z={k:np.asarray(a@E.T) for k,a in xs.items()}
        old=old_records.get((condition,representation,d))
        selected=None
        if old and 'step2_evaluation' in old:
            selected=old['step2_evaluation']['target']['selection']['C']
        prob,selection,clf=fit_logistic(z,y,g,selected_c=selected)
        record={'pop':pop,'fold':fold,'draw':draw,'unit':name,'condition':condition,'representation':representation,'d':d,
                'selection':selection,'new_model_sha256':model_hash,**metrics(y,prob,g)}
        if old:
            record['old_AP']=old['AP'];record['AP_replay_difference']=record['AP']-old['AP']
            assert abs(record['AP_replay_difference'])<1e-5,(name,key,record['AP'],old['AP'])
        saved_marker=None
        if d==50 and condition in ctx['conditions']:
            mm,saved_marker=marker_metrics(z,E,D[:,ctx['markers']],b[ctx['markers']],nonlinear,marker,g,y)
            record['marker']=mm
            if old:
                for field in ['decoder_marker_mse','ridge_marker_mse']:
                    assert np.isclose(mm[field],old['primary'][field],atol=1e-7,rtol=1e-7),(name,key,field,mm[field],old['primary'][field])
        record['predictions']=str(pp.relative_to(HERE))
        record['prediction_sha256']=save_predictions(pp,ctx,y,g,prob,clf,saved_marker)
        record['seconds']=time.monotonic()-t0
        write_json(checkpoint,record);result.append(record)
        print('EVALUATED',name,key,'AP',round(record['AP'],6),'seconds',round(record['seconds'],1),flush=True)
    assert all(sha(p)==h for p,h in original_hashes.items())
    out={'unit':name,'pop':pop,'fold':fold,'draw':draw,'complete':True,'utc':utc(),'seconds':time.monotonic()-start,
         'old_sources_unchanged':original_hashes,'records':result}
    write_json(dest,out);log('unit_evaluated',unit=name,records=len(result),seconds=out['seconds'],output=str(dest))
    print('EVALUATION_DONE',name,len(result),round(out['seconds']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['unit','reference']);p.add_argument('pop',choices=['Vd2','MAIT','cDC2']);p.add_argument('fold',type=int);p.add_argument('draw',type=int,nargs='?',default=0)
    a=p.parse_args()
    try:
        if a.mode=='reference': reference(a.pop,a.fold)
        else: unit(a.pop,a.fold,a.draw)
    except Exception as e:
        log('evaluation_failed',mode=a.mode,pop=a.pop,fold=a.fold,draw=a.draw,error=repr(e));raise

