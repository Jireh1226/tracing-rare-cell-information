import numpy as np
from scipy import sparse
from evaluate_main import marker_evaluation
from study_core import cross_term_outputs


def test_sparse_interventions_match_direct_dense_algebra():
    rng = np.random.default_rng(31)
    x = rng.uniform(size=(12,9))
    x[x<.5]=0
    W = rng.normal(size=(3,9))
    b = rng.normal(size=9)
    marker,reference = np.array([1,3]),np.array([5,6])
    mean = x.mean(0)
    labels = np.array(['cDC2']*5+['Pre-cDC']*7)
    for relu in [True,False]:
        result = marker_evaluation(sparse.csr_matrix(x),W,b,marker,reference,mean,labels,relu)
        for name,source in [('target_markers',marker),('reference_markers',reference),('remaining_genes',np.array([0,2,4,7,8]))]:
            intact,removed,replaced,_ = cross_term_outputs(x,W,b,marker,source,relu,mean)
            expected = ((removed[:5]-x[:5,marker])**2).mean()-((intact[:5]-x[:5,marker])**2).mean()
            np.testing.assert_allclose(result['cross_terms'][name]['target']['removed_minus_intact_mse'],expected,atol=1e-10)
            expected = ((replaced[:5]-x[:5,marker])**2).mean()-((intact[:5]-x[:5,marker])**2).mean()
            np.testing.assert_allclose(result['cross_terms'][name]['target']['mean_replaced_minus_intact_mse'],expected,atol=1e-10)
