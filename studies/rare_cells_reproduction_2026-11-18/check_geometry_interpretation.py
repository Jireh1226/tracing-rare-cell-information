"""Counterexamples used to limit interpretation, not a biological experiment."""
from pathlib import Path
import json
import numpy as np

def d(w,j):
    norm2=float(w[:,j]@w[:,j]);den=float(np.sum((w.T@w[:,j])**2))
    return norm2*norm2/den if den else 0.

def main():
    w=np.array([[1.,1.],[0.,1.]])
    smaller=w.copy();smaller[:,0]*=.1
    cosine=lambda v:float(v[:,0]@v[:,1]/np.linalg.norm(v[:,0])/np.linalg.norm(v[:,1]))
    assert np.isclose(cosine(w),cosine(smaller)) and d(smaller,0)<d(w,0)
    # Two perfectly correlated nonnegative inputs share one linear coordinate,
    # yet the decoder reconstructs both exactly without ReLU filtering.
    x=np.repeat(np.linspace(0,1,11)[:,None],2,axis=1)
    pooling=np.array([[1.,1.]])/np.sqrt(2)
    pred=(x@pooling.T)@pooling
    np.testing.assert_allclose(pred,x,atol=1e-12)
    own_only=x[:,0]*pooling[0,0]**2
    cross_benefit=float(np.mean((own_only-x[:,0])**2)-np.mean((pred[:,0]-x[:,0])**2))
    assert cross_benefit>0
    report={'status':'passed','norm_change_without_angle_change':{
        'original_D':d(w,0),'rescaled_D':d(smaller,0),
        'original_cosine':cosine(w),'rescaled_cosine':cosine(smaller)},
        'exact_linear_pooling':{'D':d(pooling,0),'reconstruction_mse':float(np.mean((pred-x)**2)),
        'other_feature_contribution_benefit':cross_benefit},
        'meaning':'Lower D does not prove angles became more aligned. Useful cross-contributions and exact retention can arise from correlated pooling in a linear model.'}
    root=Path(__file__).resolve().parent/'output'
    (root/'GEOMETRY_INTERPRETATION_CHECK.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
