"""A layer along the lattice: the start's factor with a reference that never squares the
energy's root, and where the start's energy sits (mean stage, first-moment stage)."""
import sys, numpy as np
from gs2d import *
print('case th L d kind | leaves dofs | rows J | factor J (root reference) | factor by the squared reference or FAIL | mean stage alone: start / least on shared functions | share of the start energy in own functions | cond S')
for case, th, L, ds in (('fine', 40, 1, (1e-3, 1e-6)), ('fine', 90, 1, (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8)), ('fine', 87, 1, (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8)), ('fine', 90, 0, (1e-2, 1e-4, 1e-6))):
    for d in ds:
        M = make(6, L, case, np.radians(th), d)
        sJ = Start(M, 'J')
        D = np.vstack(M.roots) / sJ.dg
        sh = np.where(~M.own)[0]
        for kind in ('smooth', 'white'):
            g = data(sJ, kind)
            u = sJ.apply(g)
            E = np.sum((D @ u) ** 2)
            ur, Er = reference_qr(sJ, g)
            try:
                u2, strength, cS = reference(sJ, g)
                f2 = '%.3f' % np.sqrt(E / (u2 @ sJ.Kh @ u2))
            except Exception:
                f2 = 'FAIL'
            r = sJ.Bh @ u - g
            rT = (np.abs(r) / (np.abs(sJ.Bh) @ np.abs(u) + np.abs(g))).max()
            # mean stage alone
            us = u.copy(); us[M.own] = 0
            rows0 = np.array([j for j in sJ.i0 if j != 3 * sJ.g])
            um, Em = reference_qr(sJ, g, cols=sh, rows=rows0)
            Es = np.sum((D @ us) ** 2)
            uo = u - us
            print('%s %d %d %.0e %s | %d %d | %.1e | %.3f | %s | %.3f | %.3f | %.1e' % (case, th, L, d, kind, M.nl, len(sJ.dg), rT, np.sqrt(E / Er), f2, np.sqrt(Es / Em), np.sum((D @ uo) ** 2) / E, sJ.condS), flush=True)
