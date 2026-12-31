"""Flow with inertia (one step from rest, density/step = a), towards the wall: the judge sums friction + a |u|^2 of the solved flow with own points and sets it beside the own round reference (axj.py).
python aui.py A|B '{...}' reference(in 6 pi) k"""
import numpy as np, sys, json
from aud import *
def grays(gap, k, rng, H, lay):
    q = np.sqrt(2*gap); th = [0]; w = .4*q
    while th[-1] + w < np.pi - .1: th.append(th[-1] + w); w = min(w*1.3, .2)
    th = np.array(th + [np.pi]); g, wg = np.polynomial.legendre.leggauss(k); g = (g + 1)/2; wg = wg/2; nf = 14*k; ph = (np.arange(nf) + rng.random())/nf*2*np.pi; h = 1 + gap; gr = np.r_[0, lay*np.array([.5, 1.2, 2.2, 4, 7, 12])]; far = np.r_[.5, .75, 1.1, 1.6, 2.6, 4.5, 8, 16, 40]; X, W = [], []
    for a, b in zip(th[:-1], th[1:]):
        for t, wt in zip(a + (b - a)*g, wg*(b - a)):
            wall = np.cos(t) > h/50; end = h/np.cos(t) - 1 if wall else 40.; s = np.r_[gr, far]; e = np.r_[s[s < (end/2 if wall else end)], (end - s[s < end/2])[::-1] if wall else end]; e = np.unique(e.round(13))
            for lo, hi in zip(e[:-1], e[1:]):
                if hi - lo < 1e-9: continue
                r = 1 + lo + (hi - lo)*g; w = wt*wg*(hi - lo)*r*r*np.sin(t)*2*np.pi/nf; X.append(np.stack([np.sin(t)*np.outer(r, np.cos(ph)), np.sin(t)*np.outer(r, np.sin(ph)), -np.cos(t)*r[:, None]*np.ones(nf)], -1).reshape(-1, 3)); W.append(np.repeat(w, nf))
    return np.concatenate(X) + [0, 0, h], np.concatenate(W)
w, kw, ref, ks = sys.argv[1], json.loads(sys.argv[2]), float(sys.argv[3]), [int(v) for v in sys.argv[4].split(',')]
M = {'A': A, 'B': B}[w](kw, 'z'); a = kw.get('a') or kw['inertia']; C = 6*np.pi; r = dict(form=w, kw=kw, ref=ref, **M.info, theirs=100*(M.E/C/ref - 1)); rng = np.random.default_rng(5); sh = np.array([M.c[0], M.c[1], 0])
for k in ks:
    X, W = grays(M.gap, k, rng, M.H, a**-.5); E = np.zeros(2)
    for i in range(0, len(X), 3000): u, st = M.ev(X[i:i + 3000] + sh); q = W[i:i + 3000]; E += 2*q@(st**2).sum(1), a*(q@(u**2).sum(1))
    r[f'k{k}'] = dict(points=len(X), mine=100*(E.sum()/C/ref - 1), friction=E[0]/C, inertia=E[1]/C)
print(json.dumps(r))
