"""slope of the forces by place: differences over 1e-2, 1e-3, 1e-4 cell at a few places, for rules of points"""
import sys, numpy as np
from g2 import *
h, nt, ne, qr, ql, cut = float(sys.argv[1]), *[int(v) for v in sys.argv[2:7]]; P = Prob([Disc(RR, .2, nt, ne) for _ in 'ab'], h, qr=qr, ql=ql); P.cut = bool(cut); cell = .1; O = {}
for q in (-.153, -.047, .0031, .0217, .0913):
    for p, a in ((0, 0.), (1, 2000.)):
        for D in (1e-2, 1e-3, 1e-4, 1e-5):
            X = [read(resist(P, pair(q+e*D*cell), (a,))[0]) for e in (-1, 1)]
            for k in X[0]: O.setdefault((p, k), []).append((X[1][k]-X[0][k])/(2*D*cell))
            if D == 1e-2: S0 = {k: np.linalg.norm(X[0][k]) for k in X[0]}
        for k in S0: O.setdefault((p, k, 's'), []).append(S0[k])
print(sys.argv[1:], 'points', P.np)
for p in (0, 1):
    o = []
    for k in ('slide', 'press', 'turn', 'hslide', 'hpress', 'hturn'): v = np.array(O[p, k]).reshape(5, 4, -1); r = np.linalg.norm(v-v[:, 2:3], axis=2)/np.maximum(np.linalg.norm(v[:, 2], axis=1), 1e-30)[:, None]; o.append('%s %s' % (k, ' / '.join('%.0e' % x for x in r[:, [0, 1, 3]].max(0))))
    print(('REST', 'FLAG')[p], 'slope over 1e-2, 1e-3, 1e-5 cell against 1e-4, worst place, relative:', ' | '.join(o), flush=True)
