"""python slv.py h SEED K ..: steps of the iterative solver against squeezability, with controls that change only the helper: full; split (a cell's patch holds one family at a time); thin (rest family not on the wide cells); both; point (single numbers in place of patches); none (no wide solve). Box, two loads; K = const is the yardstick"""
import sys, time, numpy as np, scipy.linalg as sl, core, kit
from core import Field
from core.steps import Sweep
from laws.viscosity import Viscosity
from laws.volume import Volume
from laws.given import Given
h, seed = float(sys.argv[1]), int(sys.argv[2]); S = kit.Scene(seed, 'box', .15); c = S.c; Fs = [lambda X: np.stack([1+0*X[:, 0], .3+0*X[:, 0]]), lambda X: -4*(X-c).T]
def variant(sp, o, how):
    free = sp.used; fam = {}; wide = {}
    for key, col in sp.col.items():
        for i in range(sp.wide[col]): fam[col+i] = key[1] if len(key) == 6 else 'n'
    f = np.array([fam[c_] for c_ in free]); w = Sweep(sp, sp.now, free, sp.helper[free]); I = np.eye(len(free))
    if how in ('split', 'both'): P = [q for p in w.P for q in (p[f[p] == 'z'], p[f[p] != 'z']) if len(q)]; w.P = P; w.C = [sl.cho_factor(w.A[np.ix_(p, p)]+1e-10*np.eye(len(p)), lower=True) for p in P]
    if how in ('thin', 'both'):                                                # drop wide members made of the rest family
        rest = np.isin(f, ('u', 'v')); k = abs(w.E[rest]).max(0) < 1e-14 if rest.any() else np.ones(w.E.shape[1], bool); w.E = w.E[:, k]; w.c0 = sl.cho_factor(w.E.T@w.A@w.E+1e-10*np.eye(k.sum()), lower=True)
    if how == 'point': w.P = [np.array([i]) for i in range(len(free))]; w.C = [sl.cho_factor(w.A[np.ix_(p, p)]+1e-10*np.eye(1), lower=True) for p in w.P]
    if how == 'none': w.E = w.E[:, :1]*0+I[:, :1]; w.E = w.E/np.sqrt(w.E.T@w.A@w.E); w.c0 = sl.cho_factor(w.E.T@w.A@w.E, lower=True)
    b = o.F-(sp.now@sp.x0now)[:, None]*0; r = []
    for j in (0, 1): H = w.steps(b[free, j], o.Z[free, j], 250, 1e-8); r.append([next((i+1 for i, x in enumerate(H) if x < e), -1) for e in (1e-4, 1e-6, 1e-8)])
    return r
for K in sys.argv[3:]:
    t = time.time(); K_ = None if K == 'const' else float(K); o = core.solve(dict(room=S.room, polys=[S.P], laws=[[Viscosity(1.)], [Viscosity(1.)]+([Volume(K_)] if K_ else [])+[Given('force', (lambda f: lambda q: f(q.x))(f), i) for i, f in enumerate(Fs)]], fields=[Field('v', 'flow', ('force',), net='volume rate')], cases=2), h, tuple(S.shift*h)); d = dict(h=h, seed=seed, K=K, N=o.sp.N)
    for how in ('full', 'split', 'thin', 'both', 'point', 'none'):
        if how == 'point' and o.sp.N > 3500: continue
        d[how] = variant(o.sp, o, how)
    d['sec'] = round(time.time()-t, 1); kit.say(d)
