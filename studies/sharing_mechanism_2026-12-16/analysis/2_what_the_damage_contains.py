"""Damage = mean((new output - truth)^2) - mean((output - truth)^2) = mean(change^2) + 2 mean(error x change), exactly.
The first part is the neuron's own effect on the output. The second depends on the error the model already makes. Both were saved by the earlier review (jarvis_eval.json)."""
from common import *
J = load(PROJECT / 'neuron_sharing_review_2026-12-15/results/jarvis_eval.json'); names = ['HCA_BM_BM3', 'HCA_BM_BM7', 'HCA_BM_BM8', 'HCA_BM_BM1', 'HCA_BM_BM6', 'HCA_BM_BM2', 'HCA_BM_BM4', 'HCA_BM_BM5']
for model in ['hidden', 'original']:
    R, obs = {}, observed(model=model)
    for r in J['fits']:
        if r['model'] == model:
            for D in r['donors']: R[r['seed'], names.index(D['donor']), r['arm']] = (D['g'], r['lead'])
    own = lambda i: (lambda s, d, a: np.array(R[s, d, a][0][i]['own'])); cross = lambda i: (lambda s, d, a: np.array(R[s, d, a][0][i]['cross'])); tot = lambda i: (lambda s, d, a: own(i)(s, d, a) + cross(i)(s, d, a))
    err = max(np.abs(tot(i)(*k) - np.array(obs[k][n]['mean'])).max() for k in R for i, n in enumerate(['target', 'precursor'])); print(f'\n================ {"hidden-ReLU networks (the sharing experiment)" if model == "hidden" else "original linear-encoder networks, same cells and starting weights"}: own + coupling equals the archived damage to within {err:.1e}')
    sel = dict(cdc2=lambda k: [R[k][1][0]], pre=lambda k: [R[k][1][1]], other=lambda k: [u for u in range(8) if u not in R[k][1]], all=lambda k: list(range(8)))
    for i, pop in enumerate(['cDC2 cells, cDC2 markers', 'precursors, precursor markers']):
        print(f'-- {pop} (raw squared-error units)')
        for nm, lab in [('cdc2', 'cDC2 leader'), ('pre', 'precursor leader'), ('other', 'other neurons, total'), ('all', 'all eight, total')]:
            for part, g in [('damage', tot(i)), ('  its own effect on the output', own(i)), ('  coupling with existing error', cross(i))]: line(f'{lab}: {part}', table(lambda s, d, a: g(s, d, a)[sel[nm]((s, d, a))].sum()))
    line('mean signed error on cDC2 markers (output - truth)', table(lambda s, d, a: np.mean(R[s, d, a][0][0]['bias']))); line('mean squared error on cDC2 markers, intact', table(lambda s, d, a: R[s, d, a][0][0]['intact']))
    line('mean squared error on precursor markers, intact', table(lambda s, d, a: R[s, d, a][0][1]['intact'])); line('mean signed error on precursor markers', table(lambda s, d, a: np.mean(R[s, d, a][0][1]['bias'])))
    print('-- the sharing score from each part'); line('score from damage (as reported)', table(lambda s, d, a: schoener(share(tot(0)(s, d, a)), share(tot(1)(s, d, a))))); line('score from own effect only', table(lambda s, d, a: schoener(share(own(0)(s, d, a)), share(own(1)(s, d, a)))))
    line('cDC2 leader share, own effect only', table(lambda s, d, a: share(own(0)(s, d, a))[R[s, d, a][1][0]])); line('precursor leader share, own effect only', table(lambda s, d, a: share(own(0)(s, d, a))[R[s, d, a][1][1]]))
