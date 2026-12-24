"""where.py CASE h hw lw: which rows are left after the direct solve, and what their pieces look like."""
import sys, numpy as np
from run2 import system
from cases import CASES
from levels import leaf_level
from loop import Sys, Direct
c = CASES[sys.argv[1]]; h = float(sys.argv[2]); hws = [float(x) for x in sys.argv[3].split(',')]; lw = float(sys.argv[4])
rig, dc = system(c, h, hws, lw, keep=True); S = Sys(leaf_level(dc), dc.pj); X = Direct(S, lambda *a: None); U, p, i = X.solve(dc.F, dc.G); print(i, X.info)
r = abs(dc.pj(S.B @ U) - dc.G).max(1).reshape(-1, 4); o = np.argsort(-r.max(1))[:6]; print('rows left, total', np.linalg.norm(r), 'of', np.linalg.norm(dc.G))
P = abs(dc.pj(p)).max(1).reshape(-1, 4)
for j in o:
    l = dc.leaves[j]; cf = dc.cell(l.k, l.I); nb = [e for e in dc.edges if j in e]
    print('leaf', j, 'level', l.k, 'share %.2e' % (l.vol / l.h**3), 'box/h', np.round(l.l / l.h, 4), 'own', len(cf.ow), 'left', ['%.1e' % x for x in r[j]], 'mult', ['%.1e' % x for x in P[j]], 'joined', len(nb), 'pts', len(l.q[1]))
