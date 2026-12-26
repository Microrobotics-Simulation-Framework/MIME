"""Controls of the finder: how often a planted step of a given size in a smooth path is found (S over 20), and how often the toys fail or pass, at random places."""
import numpy as np, t1
rng = np.random.default_rng(5); q = lambda *a, **k: None; f = lambda s, J, s0: (np.array([2+.5*np.sin(1.3*s)+(J*2 if s > s0 else 0)]), np.stack([np.sin(3*s+np.arange(300)/50.)])*(1+J*(s > s0)))
for J in (0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, .1):
    n = 0
    for _ in range(40): s0 = rng.random(); n += max(t1.verdict(t1.search(lambda s: f(s, J, s0), log=q))['S']) > 20
    print('planted step', J, 'found', n, 'of 40')
for k in ('rows', 'drop', 'soft'):
    S = []
    for _ in range(20): o = rng.random(); g = t1.toy(k); S.append(max(t1.verdict(t1.search(lambda s: g(s+o), log=q))['S']))
    print('toy', k, 'steepness least, most', min(S), max(S))
