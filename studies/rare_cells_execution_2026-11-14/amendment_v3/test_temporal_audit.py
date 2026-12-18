import copy
import numpy as np
import pandas as pd
import pytest
from audit_temporal_v3 import check_interval, check_contrasts, check_coverage, check_component_join


def record(values):
    a=np.asarray(values); m=float(a.mean())
    h=2.7764451051977987*a.std(ddof=1)/np.sqrt(5)
    return dict(seeds=a.tolist(),mean=m,low=m-h,high=m+h)


def test_interval_detects_wrong_pairing_and_uncertainty():
    a=np.array([.01,.03,-.02,.02,.04]); r=record(a)
    check_interval(r,a)
    with pytest.raises(AssertionError): check_interval(r,a[::-1])
    bad=copy.deepcopy(r);bad['high']+=.01
    with pytest.raises(AssertionError):check_interval(bad,a)


def test_all_duration_contrast_types_are_rebuilt():
    scores=[]; geometry=[]
    for seed in range(5):
        for epoch in [400,800,1600]:
            for condition,offset in [('zero',0),('low',1),('weighted',3),('high',5)]:
                value=.1+offset*(seed+1)*epoch/1e6
                scores.append(dict(seed=seed,epoch=epoch,condition=condition,decoder='original',
                    subset='all_target',gene='PANEL',variation_skill=value,mse=1-value))
                geometry.append(dict(seed=seed,epoch=epoch,condition=condition,gene='PANEL',D=value/10))
    base=dict(decoder='original',subset='all_target',gene='PANEL',contrast='weighted minus low')
    delta=lambda e:np.arange(1,6)*2*e/1e6
    summary=dict(
        conditional_contrasts=[base|dict(epoch=800,metric='mse')|record(-delta(800))],
        conditional_changes=[base|dict(from_epoch=400,to_epoch=1600,metric='variation_skill')|
            record(delta(1600)-delta(400))],
        persistence=[base|dict(reference_mean=float(delta(400).mean()),positive_reference_eligible=True)|
            record(delta(1600)-.75*delta(400))],
        geometry_contrasts=[dict(gene='PANEL',contrast='weighted minus low',epoch=1600)|record(delta(1600)/10)],
        geometry_changes=[dict(gene='PANEL',contrast='weighted minus low',from_epoch=800,to_epoch=1600)|
            record((delta(1600)-delta(800))/10)])
    assert check_contrasts(summary,pd.DataFrame(scores),pd.DataFrame(geometry))==5
    wrong=copy.deepcopy(summary);wrong['persistence'][0]['positive_reference_eligible']=False
    with pytest.raises(AssertionError):check_contrasts(wrong,pd.DataFrame(scores),pd.DataFrame(geometry))


def test_component_join_requires_matching_values_and_full_coverage():
    meta=dict(fold=0,seed=0,epoch=800,model='relu',condition='low',gene='GENE',decoder='original')
    comp=pd.DataFrame([meta|dict(donor=d,variation_gain=.2,variation_gain_normalized=.1,reference_mse=2.)
                       for d in ['a','b']])
    pred=pd.DataFrame([meta|dict(donor=d,subset='all_target',variation_gain=.2,variation_skill=.1,mean_mse=2.)
                       for d in ['a','b']])
    assert check_component_join(comp,pred)==2
    with pytest.raises(AssertionError):check_component_join(comp.iloc[:1],pred)
    wrong=pred.copy();wrong.loc[0,'variation_skill']=.2
    with pytest.raises(AssertionError):check_component_join(comp,wrong)
    with pytest.raises(pd.errors.MergeError):check_component_join(pd.concat([comp,comp]),pred)


def test_coverage_rejects_missing_or_repeated_records():
    context=dict(decoder='original',subset='all_target',gene='PANEL')
    metrics=['mse','skill','variation_skill','variation_gain','bias_gain']
    contrasts=['low minus zero','weighted minus low','low minus high']
    summary=dict(
        conditional_contrasts=[context|dict(metric=m,contrast=c,epoch=e)
                              for m in metrics for c in contrasts for e in [400,800,1600]],
        conditional_changes=[context|dict(metric=m,contrast=c,from_epoch=e,to_epoch=1600)
                             for m in metrics for c in contrasts for e in [400,800]],
        persistence=[context|dict(contrast=c) for c in contrasts[:2]],
        geometry_contrasts=[dict(gene='PANEL',contrast=c,epoch=e)
                            for c in contrasts[1:] for e in [400,800,1600]],
        geometry_changes=[dict(gene='PANEL',contrast=c,from_epoch=e,to_epoch=1600)
                          for c in contrasts[1:] for e in [400,800]])
    scores=pd.DataFrame([context]); geometry=pd.DataFrame([dict(gene='PANEL')])
    assert check_coverage(summary,scores,geometry)['conditional_contrasts']==45
    wrong=copy.deepcopy(summary);wrong['persistence']=[]
    with pytest.raises(AssertionError):check_coverage(wrong,scores,geometry)
    wrong=copy.deepcopy(summary);wrong['geometry_changes'].append(wrong['geometry_changes'][0])
    with pytest.raises(AssertionError):check_coverage(wrong,scores,geometry)
