"""What each explanation predicts for the two things we measure: damage (absolute) and the normalized sharing score.
One marker, target y = 1, output = c1 + c2 + c3. Neuron 1 serves cDC2 cells only, neuron 2 serves both groups, neuron 3 serves precursors only.
Removing neuron k changes the squared error by (r - (-c_k))^2 - r^2 = c_k^2 + 2 r c_k with r = y - output (the shortfall). All arithmetic is exact."""
import numpy as np
def damage(c, y): r = y - sum(c); return np.array([k * k + 2 * r * k for k in c])
def share(x): x = np.maximum(x, 0); return x / x.sum()
def score(a, b): return np.minimum(share(a), share(b)).sum()
P = [0.0, 0.7, 0.3]; pre = damage(P, 1.0)          # precursors: identical in every row, perfect fit, mostly the shared neuron
rows = [('start, perfect fit', [.70, .30, 0], 1.0), ('1. distinct falls 20%, shared unchanged', [.56, .30, 0], 1.0), ('2. shared rises 20%, distinct unchanged', [.70, .36, 0], 1.0),
        ('3. both: distinct falls 20%, shared rises 20%', [.56, .36, 0], 1.0), ('4a. every contribution falls 20% (common scale)', [.56, .24, 0], 1.0), ('4b. network unchanged, cells express 10% more', [.70, .30, 0], 1.1)]
print(f"{'case':50s}{'damage 1':>10s}{'damage 2':>10s}{'own 1':>8s}{'own 2':>8s}{'shortfall':>11s}{'score':>8s}{'score from own effect':>23s}")
for name, c, y in rows:
    d, own = damage(c, y), np.square(c); print(f'{name:50s}{d[0]:10.3f}{d[1]:10.3f}{own[0]:8.3f}{own[1]:8.3f}{y - sum(c):11.2f}{score(d, pre):8.3f}{score(own, np.square(P)):23.3f}')
e = .14; assert np.allclose(damage([.7 - e, .3, 0], 1)[:2], [.7**2 - e**2, .3**2 + 2 * e * .3])
print('\nExplanation 1 from a perfect fit, exactly: if c1 falls by e and c2 stays, damage 1 = c1^2 - e^2 (flat to first order) and damage 2 = c2^2 + 2 e c2 (rises to first order).')
rng = np.random.default_rng(0); up = tot = 0          # general statement: shared damages fixed, only damage of neurons serving cDC2 alone falls, precursor profile fixed
for _ in range(20000):
    c, p = rng.exponential(size=8), rng.exponential(size=8); p[:3] = 0; new = c.copy(); new[:3] *= rng.uniform(0, 1); tot += 1; up += score(new, p) >= score(c, p) - 1e-12
print(f'Random eight-neuron profiles with three neurons that serve cDC2 alone: lowering only those three raised or kept the score in {up:,} of {tot:,} cases.')
