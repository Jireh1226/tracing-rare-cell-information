"""Mean-preserving channel sources and within-donor affine readouts."""
import numpy as np


def center_groups(x,groups):
    x=np.asarray(x,float);out=x.copy()
    for group in np.unique(groups):
        ix=np.asarray(groups)==group;out[ix]-=out[ix].mean(0)
    return out


def fit_within(z,y,groups):
    z=np.asarray(z,float);y=np.asarray(y,float)
    if y.ndim==1:y=y[:,None]
    dz=center_groups(z,groups);dy=center_groups(y,groups)
    weights=np.zeros(len(z))
    for group in np.unique(groups):
        ix=np.asarray(groups)==group;weights[ix]=1/(len(np.unique(groups))*ix.sum())
    beta,residual,rank,s=np.linalg.lstsq(dz*np.sqrt(weights[:,None]),dy*np.sqrt(weights[:,None]),rcond=None)
    intercept=weights@y-(weights@z)@beta
    return beta,intercept,dict(rank=int(rank),singular_values=s)


def sources(z,y,q,mean_context,mean_marker,replacement=None):
    z=np.asarray(z,float);y=np.asarray(y,float);q=np.asarray(q,float)
    r=y if replacement is None else np.asarray(replacement,float)
    context=z-y[:,None]*q;cc=context-mean_context
    norm=float(np.linalg.norm(q));base=np.asarray(mean_context)+q*mean_marker
    if norm==0:
        ray=np.zeros_like(z);u=cc
    else:
        v=q/norm;ray=(cc@v)[:,None]*v;u=cc-ray
        np.testing.assert_allclose(u@v,0,atol=1e-10)
    direct=(r-mean_marker)[:,None]*q
    result=dict(neither=base+u,context=base+u+ray,direct=base+u+direct,both=base+u+ray+direct)
    np.testing.assert_allclose(result['both'],z+(r-y)[:,None]*q,atol=1e-10)
    np.testing.assert_allclose(result['neither']+ray+direct,result['both'],atol=1e-10)
    return result,dict(norm=norm,context_ray=ray,direct_ray=direct)


def reassign(values,groups,rng):
    values=np.asarray(values);groups=np.asarray(groups);indices=np.empty(len(values),dtype=int)
    for group in np.unique(groups):
        ix=np.flatnonzero(groups==group);indices[ix]=rng.choice(ix,len(ix),replace=True)
    return values[indices],indices


def metric(y,p,reference):
    y=np.asarray(y,float);p=np.asarray(p,float);reference=np.asarray(reference,float)
    if y.ndim==1:y=y[:,None];p=p[:,None];reference=reference[:,None]
    error=y-p;variance=np.var(y,axis=0).sum();ref=np.var(reference,axis=0).sum()
    errvar=np.var(error,axis=0).sum();gain=variance-errvar
    predvar=np.var(p,axis=0).sum()
    covariance=np.mean((y-y.mean(0))*(p-p.mean(0)),axis=0).sum()
    np.testing.assert_allclose(gain,2*covariance-predvar,atol=1e-9,rtol=1e-9)
    return dict(n=len(y),mse=float(np.square(error).mean()),bias_squared=float(np.square(error.mean(0)).mean()),
        variance_sum=float(variance),reference_variance_sum=float(ref),error_variance_sum=float(errvar),
        prediction_variance_sum=float(predvar),covariance_sum=float(covariance),
        variation_gain=float(gain),variation_skill=float(gain/ref) if ref>0 else np.nan,
        centered_r2=float(1-errvar/variance) if variance>0 else np.nan)


def original_prediction(code,Q,W,b,columns):
    # z_W = z_Q Q W^T. This changes coordinates, not the trained function.
    return np.maximum(np.asarray(code)@(Q@W.T)@W[:,columns]+b[columns],0.)
