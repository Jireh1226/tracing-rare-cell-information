import numpy as np
from channel_core import sources,fit_within,reassign,metric,original_prediction


def test_source_and_decoder_identities():
    rng=np.random.default_rng(1);W=rng.normal(size=(3,5));_,_,Q=np.linalg.svd(W,full_matrices=False)
    x=rng.normal(size=(100,5));z=x@Q.T;q=Q[:,0];b=rng.normal(size=5)
    c=z-x[:,0,None]*q;r=rng.normal(size=100)
    s,_=sources(z,x[:,0],q,c.mean(0),x[:,0].mean(),r)
    xx=x.copy();xx[:,0]=r
    np.testing.assert_allclose(s['both'],xx@Q.T,atol=1e-12)
    np.testing.assert_allclose(original_prediction(s['both'],Q,W,b,np.arange(5)),
        np.maximum((xx@W.T)@W+b,0),atol=1e-11)
    rotation,_=np.linalg.qr(rng.normal(size=(3,3)))
    ss,_=sources(z@rotation,x[:,0],rotation.T@q,c.mean(0)@rotation,x[:,0].mean(),r)
    for key in s:np.testing.assert_allclose(ss[key],s[key]@rotation,atol=1e-12)


def test_donor_means_not_innovation():
    rng=np.random.default_rng(2);groups=np.repeat([0,1],10000)
    x=groups[:,None]*100.;y=groups*100.+rng.normal(size=len(groups))
    beta,intercept,_=fit_within(x,y,groups)
    np.testing.assert_allclose(beta,0)
    for g in [0,1]:
        ix=groups==g
        assert abs(metric(y[ix],x[ix,0],y[ix])['variation_skill'])<1e-12


def test_dedicated_pooling_and_neglected_controls():
    rng=np.random.default_rng(3);n=30000;r=rng.normal(size=n);background=rng.normal(size=n)
    train=np.arange(0,n,2);test=np.arange(1,n,2)
    for label,q,z,expected in [
        ('dedicated',np.array([1.,0]),np.column_stack([r,background]),1.),
        ('overlap',np.array([1/np.sqrt(2),0]),np.column_stack([(r+background)/np.sqrt(2),rng.normal(size=n)]),.5),
        ('predictable_overlap',np.array([1/np.sqrt(2),0]),np.column_stack([(r+background)/np.sqrt(2),background]),1.),
        ('absent',np.array([0.,0]),np.column_stack([background,rng.normal(size=n)]),0.)]:
        c=z-r[:,None]*q;s,_=sources(z,r,q,c[train].mean(0),r[train].mean())
        beta,intercept,_=fit_within(s['both'][train],r[train],np.zeros(len(train)))
        p=(s['both'][test]@beta+intercept).ravel()
        value=metric(r[test],p,r[test])['variation_skill']
        assert abs(value-expected)<.025,(label,value)
        comp={}
        for corner in ['both','direct']:
            bb,ib,_=fit_within(s[corner][train],background[train],np.zeros(len(train)))
            comp[corner]=metric(background[test],(s[corner][test]@bb+ib).ravel(),background[test])['variation_skill']
        if label=='dedicated':assert abs(comp['both']-comp['direct'])<1e-12
        if label=='overlap':assert comp['both']-comp['direct']>.45
        if label=='predictable_overlap':assert abs(comp['both']-comp['direct'])<1e-12
        if np.linalg.norm(q)>0:
            beta,intercept,_=fit_within(s['direct'][train],r[train],np.zeros(len(train)))
            np.testing.assert_allclose((s['direct'][test]@beta+intercept).ravel(),r[test],atol=1e-10)


def test_randomization_breaks_context_only_pooling():
    rng=np.random.default_rng(4);n=30000;x=rng.normal(size=n);groups=np.zeros(n)
    train=np.arange(0,n,2);test=np.arange(1,n,2)
    r=np.empty_like(x)
    r[train],ix=reassign(x[train],groups[train],rng)
    r[test],_=reassign(x[test],groups[test],np.random.default_rng(41))
    assert len(np.unique(ix))<len(ix) # samples with replacement, not a derangement
    beta,b,_=fit_within(x[train,None],r[train],groups[train])
    assert abs(metric(r[test],(x[test,None]@beta+b).ravel(),r[test])['variation_skill'])<.005


def test_sparse_overlap_can_carry_both_sources():
    rng=np.random.default_rng(5);x=(rng.random((30000,3))<.1)*rng.random((30000,3))
    Q=np.array([[1.,-.5,-.5],[0.,np.sqrt(3)/2,-np.sqrt(3)/2]])/np.sqrt(1.5)
    z=x@Q.T;q=Q[:,0];c=z-x[:,0,None]*q
    train=np.arange(0,len(x),2);test=np.arange(1,len(x),2)
    s,_=sources(z,x[:,0],q,c[train].mean(0),x[train,0].mean())
    levels={}
    for key in s:
        beta,b,_=fit_within(s[key][train],x[train],np.zeros(len(train)))
        p=s[key][test]@beta+b
        levels[key]=[metric(x[test,0],p[:,0],x[test,0])['variation_skill'],
                     metric(x[test,1:],p[:,1:],x[test,1:])['variation_skill']]
    assert levels['both'][0]>.5 and levels['both'][1]>.5
    assert levels['both'][0]>levels['context'][0]+.4
    assert levels['both'][1]>levels['direct'][1]+.1


def test_absent_direct_correlated_copy():
    rng=np.random.default_rng(66);y=rng.normal(size=20000);z=y[:,None];q=np.array([0.])
    train=np.arange(0,len(y),2);test=np.arange(1,len(y),2);r=y.copy()
    r[train],_=reassign(y[train],np.zeros(len(train)),rng)
    r[test],_=reassign(y[test],np.zeros(len(test)),np.random.default_rng(67))
    for assigned,expected in [(y,1.),(r,0.)]:
        s,_=sources(z,y,q,z[train].mean(0),assigned[train].mean(),assigned)
        beta,b,_=fit_within(s['both'][train],assigned[train],np.zeros(len(train)))
        skill=metric(assigned[test],(s['both'][test]@beta+b).ravel(),y[test])['variation_skill']
        assert abs(skill-expected)<.005
        for v in s.values():np.testing.assert_allclose(v,z,atol=1e-14,rtol=1e-12)


def test_each_source_has_common_training_mean():
    rng=np.random.default_rng(83);z=rng.normal(size=(100,3));q=rng.normal(size=3)
    y=rng.normal(size=100);r=rng.normal(size=100)+20
    c=z-y[:,None]*q;s,_=sources(z,y,q,c.mean(0),r.mean(),r)
    for value in s.values():np.testing.assert_allclose(value.mean(0),s['both'].mean(0),atol=1e-12)


def test_correlated_averaging_can_pass_operational_sharing():
    rng=np.random.default_rng(91);b=rng.normal(size=30000);z=np.sqrt(2)*b[:,None]
    q=np.array([1/np.sqrt(2)]);train=np.arange(0,len(b),2);test=np.arange(1,len(b),2)
    r=b.copy();r[train],_=reassign(b[train],np.zeros(len(train)),rng)
    r[test],_=reassign(b[test],np.zeros(len(test)),np.random.default_rng(92))
    s,_=sources(z,b,q,(z-b[:,None]*q)[train].mean(0),r[train].mean(),r)
    y=np.column_stack([r,b]);scores={}
    for corner in ['both','direct']:
        beta,intercept,_=fit_within(s[corner][train],y[train],np.zeros(len(train)))
        p=s[corner][test]@beta+intercept
        scores[corner]=[metric(y[test,j],p[:,j],y[test,j])['variation_skill'] for j in [0,1]]
    assert scores['both'][0]>.45
    assert scores['both'][1]-scores['direct'][1]>.45
    # Passing demonstrates mixed direct transmission/pooling, not independent
    # biological features: before intervention both input columns were identical.
