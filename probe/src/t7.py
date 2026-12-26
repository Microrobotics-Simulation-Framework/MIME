"""A power cell born at size zero."""
import numpy as np
from vor import *
np.set_printoptions(precision=2, linewidth=170)
n = 8; L = (n, n); k = 2*np.pi/n; rng = np.random.default_rng(7); wf = lambda x: np.c_[np.sin(k*x[:, 0])*np.cos(k*x[:, 1]), -np.cos(k*x[:, 0])*np.sin(k*x[:, 1])]
q = np.stack(np.meshgrid(np.arange(n)+.5, np.arange(n)+.5), -1).reshape(-1, 2)
res = {}
for case in range(8):
    X = q+rng.uniform(-.3, .3, q.shape); Y = np.r_[X, [rng.uniform(2, 6, 2)]]; w = np.zeros(len(Y)); l, r = -4., 1.
    def has(x): w[-1] = x; return geom(Y, L, 'per', w)['V'][-1] > 1e-15
    for _ in range(60):
        c = (l+r)/2
        if has(c): r = c
        else: l = c
    for a in (1e4, 1.):
        for form in ('F1a', 'F1b', 'F2', 'F3', 'held'):
            f = 'F1b' if form == 'held' else form; E0 = energy(f, X, L, wf, a)[0]; o = []
            for d in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
                w[-1] = r+d
                if form != 'held': E = energy(f, Y, L, wf, a, w)[0]
                else:   # control: the newcomer brings a row but no velocity of its own (it moves as the mean of its neighbours)
                    G = geom(Y, L, 'per', w); K, B, m = ops(G, 'F1b'); N = len(Y); nb = np.r_[G['j'][(G['i'] == N-1) & (G['A'] > 0)], G['i'][(G['j'] == N-1) & (G['A'] > 0)]]
                    P = np.eye(2*N)[:, :2*N-2]
                    for b in nb: P[2*N-2, 2*b] += 1/len(nb); P[2*N-1, 2*b+1] += 1/len(nb)
                    W = wf(Y).ravel(); W0 = W[:-2]; H = P.T@(K+a*np.diag(m))@P; v, p = kkt(H, P.T@(a*m*W), B@P, np.zeros(N)); v = P@v; E = a/2*(m*(v-W)**2).sum()+v@K@v/2
                o.append(abs(E-E0)/(max(a, 2*k*k)*n*n/4))
            res.setdefault((form, a), []).append(o)
for key, v in res.items(): print(key, '|E - E without the cell| at weight above birth 1e-1..1e-5: median', np.median(v, 0), 'max', np.max(v, 0))
