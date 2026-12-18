import pandas as pd
from donor_influence import influence


def test_equal_donor_omission():
    rows=[]
    for seed in range(5):
        for donor,scale in [('d1',1),('d2',2),('d3',6)]:
            for condition,offset in [('zero',0),('low',1),('weighted',2),('high',3)]:
                v=offset*scale+seed*.01
                rows.append(dict(seed=seed,donor=donor,epoch=400,model='relu',decoder='original',
                    subset='all_target',gene='GENE',condition=condition,mse=-v,skill=v,variation_skill=v))
    _,summary=influence(pd.DataFrame(rows))
    result=[r for r in summary if r['metric']=='variation_skill' and r['contrast']=='low minus zero'][0]
    assert result['mean']==3 and result['positive_donors']==3
    assert result['omitted_donor_means']=={'d1':4.,'d2':3.5,'d3':1.5}
