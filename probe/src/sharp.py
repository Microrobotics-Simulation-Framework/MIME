"""a held cube in a box of slow flow, seen from the cube: the cube moves at speed 1 along x (and turned), walls at rest. No exact answer: each force is an upper bound (volume exact, skin exact) and must fall.
tetrahedra towards the cube's edges packed by a power gr, patch faded into the room"""
import sys, numpy as np, time
from fade import *
class Still:
    def A(s, x): return np.zeros(x.shape)
    def dA(s, x): return np.zeros(x.shape + (3,))
def axis(n, k, b, gr, half=.5):
    t = np.linspace(0, 1, k + 1) ** gr; o = half + (b - half) * t; m = np.linspace(-1, 1, n + 1); i = half * np.sign(m) * (1 - (1 - abs(m)) ** gr); return np.r_[-o[:0:-1], i, o[1:]]
n, gr, b, q = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); k = round((b - .5) * n); t0 = time.time(); a = axis(n, k, b, gr); X, T = lattice([a] * 3, lambda c: (abs(c) > .5).any(1)); M = Mesh(X, T)
g = setgauge(1 / n); S = Faded(M, 1.5, 3 * n, np.zeros(3), .5, b, q); K = S.matrix(); sk = M.skin(on(.5)); wt, wv = S.told(Still()); d = K.diagonal(); hid = np.setdiff1d(np.flatnonzero(d <= 1e-8 * np.median(d[M.ndof():])), np.r_[wt, np.arange(M.ndof())]); told = np.unique(np.r_[sk, wt, hid]); o = {}
for nm, U, W in (('slide', (1, 0, 0), (0, 0, 0)), ('turn', (0, 0, 0), (0, 0, 1))):
    x = np.zeros(S.n); y = M.interp(*rigid(U, W)); x[sk] = y[sk]; x, oo = solve(K, told, x, nv=M.nv, cond=nm == 'slide', its=False); o.update({k: v for k, v in oo.items() if k not in o}); o[nm] = x @ (K @ x)
print(f"sharp n {n} grade {gr} patch {b} q {q} smallest/largest cell {np.diff(a).min():.1e} {np.diff(a).max():.2f} tets {M.nt} slide {o.pop('slide'):.6f} turn {o.pop('turn'):.6f} | {fmt(o)} | {time.time()-t0:.0f} s")
import resource; print("peak GiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
