"""Slide the lattice under a fixed scene: change of the drags for moves of 1e-1 to 1e-6 cell."""
import sys, json
from slim import *
kw = dict(a.split('=') for a in sys.argv[2:]); sets = kw['sets'].split(','); need = []; kind, g, h = kw['kind'], float(kw['g']), float(kw['h']); out = {}; NB = len(scene.scene(kind, g)[1]) + 1
for q in sets: need += [f for f in names(q, NB) if f not in need]
lev = max([int(f[1:]) for f in need if f[1:].isdigit()] + [0])
f = lambda o: {q: np.diag(C.solve(names(q, NB))[0]) for C in [Case(kind, g, h, need, levels=lev, p=int(kw.get('p', 3)), small=.1, nq=8, sh=(.37 + o, .21 + .6 * o))] for q in sets}
for base in (0., float(kw.get('at', .13))):
    A = f(base)
    for m in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        B = f(base + m); r = {q: float('%.2e' % (100 * abs(B[q] / A[q] - 1).max())) for q in sets}; out['%g %g' % (base, m)] = r; print(kind, g, h, base, m, r, flush=True)
json.dump(out, open(sys.argv[1], 'w'))
