import numpy as np
import pandas as pd
from followup import shapley,permutation_blocks,permute_within,technical_features,outcome


def test_shapley_additive():
    weights=np.array([2.,-1.,4.])
    values=np.array([sum(weights[j] for j in range(3) if mask&(1<<j)) for mask in range(8)])
    result,edges=shapley(values)
    np.testing.assert_allclose(result,weights)


def test_shapley_interaction():
    values=np.zeros((8,3));values[7]=[3.,-6.,9.]
    result,edges=shapley(values)
    np.testing.assert_allclose(result,np.tile([1.,-2.,3.],(3,1)))
    np.testing.assert_allclose(result.sum(0),values[7])


def test_permutation_blocks_and_transform_train_only():
    qc=pd.DataFrame(dict(library_size=[10,20,30,100,200,300],detected_genes=[2,3,4,9,10,11],
                         mitochondrial_fraction=[.1]*6))
    cycle=np.array(['a','b','a','a','a','a']);train=np.array([0,1,2]);test=np.array([3,4,5])
    donors=np.array(['T','T','T','D','D','E'])
    x,details=technical_features(qc,cycle,train)
    np.testing.assert_allclose(details['mean'][:2],[np.log1p([10,20,30]).mean(),np.log1p([2,3,4]).mean()])
    blocks,cuts=permutation_blocks(qc,cycle,train,test,donors)
    np.testing.assert_allclose(cuts,[20,3])
    for repeat in range(20):
        perm=permute_within(blocks,3,repeat)
        assert perm[2]==2 and set(perm[:2])=={0,1}


def test_outcome_identity():
    y=np.array([0.,0.,1.,2.]);p=np.array([-.1,.1,.8,1.6])
    row=outcome(y,p,.7)
    np.testing.assert_allclose(row['mse'],y.var()-row['variation_gain']+row['bias_squared'])
