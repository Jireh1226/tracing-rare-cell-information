# Quick checks of the two formulas the design would rely on. Synthetic data only.
import numpy as np
rng = np.random.default_rng(0)

# (a) Retained separation identity. Population quantities, unequal class covariances.
G = 60
def spd(scale):
    a = rng.normal(size=(G, G)); return a @ a.T / G * scale + np.diag(rng.uniform(.2, 2, G))
S0, S1, delta = spd(1.0), spd(2.0), rng.normal(size=G) * .6
worst = 0
for pi in [.005, .05, .2, .5]:
    s = pi * (1 - pi); Sw = (1 - pi) * S0 + pi * S1; S = Sw + s * np.outer(delta, delta)
    lam, vec = np.linalg.eigh(S); lam, vec = lam[::-1], vec[:, ::-1]
    for d in [1, 5, 20, 60]:
        V = vec[:, :d]; c = V.T @ delta
        direct = c @ np.linalg.solve(V.T @ Sw @ V, c)
        D = float((c ** 2 / lam[:d]).sum()); formula = D / (1 - s * D)
        worst = max(worst, abs(direct - formula) / direct)
print('(a) retained separation D/(1 - pi(1-pi)D) against direct computation: largest relative difference %.1e' % worst)

# (b) Memorisation index. G genes, N cells, background with a decaying spectrum plus isotropic noise, d retained dimensions.
G, N, d = 1500, 4000, 20
spec = np.r_[np.linspace(30, 4, 40), np.ones(G - 40)]          # background variances
U = np.linalg.qr(rng.normal(size=(G, G)))[0]
def run(n1, pi, shift=3.0, seed=0):
    r = np.random.default_rng(seed)
    X = (r.normal(size=(N, G)) * np.sqrt(spec)) @ U.T
    is_t = np.zeros(N, bool); is_t[:n1] = True
    dvec = U[:, 45] * shift * 4                                 # mean difference outside the leading background axes
    X[is_t] += dvec
    w = np.ones(N); p = n1 / N
    w[is_t] = pi * (1 - p) / (p * (1 - pi)); w /= w.sum()
    mu = w @ X; A = (X - mu) * np.sqrt(w)[:, None]
    ev, Q = np.linalg.eigh(A @ A.T); ev, Q = ev[::-1], Q[:, ::-1]
    lev = (Q[:, :d] ** 2).sum(1)                                # leverage of each cell on the top-d space
    tau2 = ((X[is_t] - X[is_t].mean(0)) ** 2).sum(1).mean()
    V = (A.T @ Q[:, :d]) / np.sqrt(ev[:d])
    # unseen target cells from the same distribution
    Xn = (r.normal(size=(2000, G)) * np.sqrt(spec)) @ U.T + dvec; Xo = (r.normal(size=(4000, G)) * np.sqrt(spec)) @ U.T
    def dp(a, b):
        za, zb = a @ V, b @ V; S = (np.cov(za.T) * (len(za) - 1) + np.cov(zb.T) * (len(zb) - 1)) / (len(za) + len(zb) - 2)
        dz = za.mean(0) - zb.mean(0); return float(np.sqrt(dz @ np.linalg.solve(S, dz)))
    return dict(kappa_fit=pi / n1 * tau2 / ev[d], lev=lev[is_t].sum(), base=pi * d, dp_fit=dp(X[is_t], X[~is_t]), dp_new=dp(Xn, Xo), ev_next=ev[d], tau2=tau2)
base = run(40, 40 / N)
print('(b) natural frequency: tau^2 %.0f, eigenvalue %d: %.2f' % (base['tau2'], d + 1, base['ev_next']))
print('    n1   share  kappa(natural spectrum)  kappa(fitted)  dims taken (expected if not special)  separation fitted / unseen')
for n1 in [20, 40, 80, 160, 320, 640]:
    for pi in [.01, .05, .2]:
        if n1 / N > pi: continue
        o = run(n1, pi)
        print('  %4d  %.2f   %6.2f   %6.2f   %6.1f (%.1f)   %.2f / %.2f' % (n1, pi, pi / n1 * o['tau2'] / base['ev_next'], o['kappa_fit'], o['lev'], o['base'], o['dp_fit'], o['dp_new']))
