"""The staged start (scalar solve, then own functions) beside the block start (all rows in one solve)."""
import sys, numpy as np
from gs2d import *
print('case th L d kind | leaves | staged: rows factor condS | block: rows factor condS')
jobs = [('fine', 40, 1, d) for d in (1e-3, 1e-6)] + [('corner_if', 50, 2, 1e-6), ('mid_if', 130, 1, 1e-6), ('hang_if', 35, 2, 1e-3)] + \
       [('fine', 90, 1, d) for d in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8)] + [('fine', 90, 0, d) for d in (1e-2, 1e-4, 1e-6)] + [('centre', 40, N, 1e-3) for N in (4, 8, 12)]
for case, th, L, d in jobs:
    M = make(L, 0, case, np.radians(th), d) if case == 'centre' else make(6, L, case, np.radians(th), d)
    sJ = Start(M, 'J')
    sB = StartBlock(sJ)
    D = np.vstack(M.roots) / sJ.dg
    for kind in ('smooth', 'white'):
        g = data(sJ, kind)
        ur, Er = reference_qr(sJ, g)
        o = []
        for s_ in (sJ, sB):
            u = s_.apply(g)
            r = sJ.Bh @ u - g
            o += [(np.abs(r) / (np.abs(sJ.Bh) @ np.abs(u) + np.abs(g))).max(), np.sqrt(np.sum((D @ u) ** 2) / Er), s_.condS]
        print('%s %d %d %.0e %s | %d | %.1e %.3f %.1e | %.1e %.3f %.1e' % (case, th, L, d, kind, M.nl, *o), flush=True)
