import json
import pandas as pd
import temporal_analysis as ta


def test_temporal_paired_contrasts(tmp_path,monkeypatch):
    here=tmp_path/'amendment_v3';out=here/'temporal/analysis';out.mkdir(parents=True)
    monkeypatch.setattr(ta,'HERE',here)
    (here/'summary').mkdir();(here/'TEMPORAL_SPEC.md').write_text('fixture')
    rows=[];old=[];geom=[];go=[];gz=[]
    for seed in range(5):
        for epoch in [400,800,1600]:
            for cond,offset in [('zero',0),('low',.01),('weighted',.03),('high',.04)]:
                score=.2+offset+epoch/100000
                base=dict(seed=seed,epoch=epoch,model='relu',condition=cond,decoder='original',
                    subset='all_target',gene='GENE',mse=1-score,skill=score,variation_skill=score)
                if epoch==400:
                    old += [base,base|{'gene':'PANEL'}]
                else:
                    rows += [base|{'donor':donor} for donor in ['d1','d2','d3']]
                for fold in range(3):
                    g=dict(seed=seed,epoch=epoch,model='relu',condition=cond,gene='GENE',fold=fold,
                        D=.01+offset/10+epoch/1e7,width=8,checkpoint=str(epoch))
                    if epoch==400:(gz if cond=='zero' else go).append(g)
                    else:geom.append(g)
    pd.DataFrame(rows).to_csv(out/'conditional.csv',index=False)
    pd.DataFrame(old).to_csv(here/'summary/conditional_seed_means.csv',index=False)
    pd.DataFrame(geom).to_csv(out/'geometry.csv',index=False)
    for source,data in [('original',go),('zero',gz)]:
        folder=tmp_path/f'amendment_v2/analysis_{source}';folder.mkdir(parents=True)
        pd.DataFrame(data).to_csv(folder/'geometry.csv',index=False)
    ta.summarize(tmp_path)
    result=json.loads((out/'SUMMARY.json').read_text())
    for r in result['conditional_changes']:assert abs(r['mean'])<1e-10
    for r in result['geometry_changes']:assert abs(r['mean'])<1e-10
    for r in result['conditional_contrasts']:
        expected={'low minus zero':.01,'weighted minus low':.02,'low minus high':-.03}[r['contrast']]
        if r['metric']=='mse':expected=-expected
        assert abs(r['mean']-expected)<1e-10
