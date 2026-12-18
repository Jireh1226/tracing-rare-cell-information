import sys, h5py, numpy as np
f = h5py.File(sys.argv[1], 'r')
print('top:', list(f.keys()))
for g in ['X', 'raw/X']:
    if g in f:
        x = f[g]
        print(g, dict(x.attrs), {k: (x[k].shape, x[k].dtype) for k in x.keys()} if isinstance(x, h5py.Group) else (x.shape, x.dtype))
obs = f['obs']
print('obs attrs:', {k: (v if np.size(v) < 5 else '...') for k, v in obs.attrs.items() if k != 'column-order'})
cols = list(obs.attrs['column-order'])
print('n obs columns', len(cols)); print(cols)
def col(name):
    c = obs[name]
    if isinstance(c, h5py.Group) and 'categories' in c:
        cats = c['categories'][:].astype(str); codes = c['codes'][:]
        return cats[codes]
    return c[:]
for name in ['donor_id', 'AIFI_L1', 'AIFI_L2', 'subject.ageGroup', 'disease', 'cohort.cohortGuid', 'assay', 'is_primary_data', 'cell_type']:
    if name in obs:
        v = col(name); u, n = np.unique(v.astype(str), return_counts=True)
        print(name, len(u), dict(zip(u[:12], n[:12])))
idx = obs[obs.attrs['_index']][:5].astype(str); print('obs index sample', idx)
for g in ['var', 'raw/var']:
    if g in f:
        v = f[g]; print(g, 'index', v.attrs['_index'], v[v.attrs['_index']][:3].astype(str), 'cols', list(v.attrs['column-order'])[:12], 'n', v[v.attrs['_index']].shape)
rv = f['raw/var'] if 'raw/var' in f else f['var']
fn = rv['feature_name']
names = (fn['categories'][:].astype(str)[fn['codes'][:]] if isinstance(fn, h5py.Group) else fn[:].astype(str))
for s in ['TRGV9', 'TRDV2', 'TRDC', 'SLC4A10', 'TRAV1-2', 'LTK']:
    print(s, int((names == s).sum()), end=' | ')
x = f['raw/X']; d = x['data'][:200000]; print('\nraw data integer:', bool(np.all(d == np.floor(d))), 'min', float(d.min()), 'max', float(d.max()), 'nnz', x['data'].shape[0], 'indptr', x['indptr'].shape)
