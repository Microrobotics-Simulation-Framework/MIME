"""Size sweep: rows left and the start's factor against the piece size, with levels."""
import sys, numpy as np
from gs2d import *
which = sys.argv[1]
cases = {'a': [('fine', 40)], 'b': [('corner_if', 50), ('corner_if', 140)], 'c': [('mid_if', 130), ('hang_if', 35)], 'd': [('fine', 90), ('fine', 87)]}[which]
print('case th L d kind | leaves dofs minarea | ref: rowS rowT | J: rowS rowT rowS2 fac condS offpos | F: rowS rowT fac condS | Jc: fac | wrongJ rowS rowS2')
for case, th in cases:
    for L in (1, 2):
        for d in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
            M = make(6, L, case, np.radians(th), d)
            sJ, sF, sC, sW = Start(M, 'J'), Start(M, 'F'), Start(M, 'J', coupled=True), Start(M, 'J', wrong=True)
            for kind in ('smooth', 'white'):
                g = data(sJ, kind)
                ur, strength, cS = reference(sJ, g)
                Er = ur @ sJ.Kh @ ur
                fac = lambda u: np.sqrt(u @ sJ.Kh @ u / Er)
                uJ = sJ.apply(g); uJ2 = uJ + sJ.apply(g - sJ.Bh @ uJ)
                uF = sF.apply(g); uC = sC.apply(g)
                uW = sW.apply(g); uW2 = uW + sW.apply(g - sW.Bh @ uW)
                mr, mJ, mJ2, mF, mC, mW, mW2 = [measures(sJ, g, u, strength) for u in (ur, uJ, uJ2, uF, uC, uW, uW2)]
                print('%s %d %d %.0e %s | %d %d %.1e | %.1e %.1e | %.1e %.1e %.1e %.3f %.1e %.2f | %.1e %.1e %.3f %.1e | %.3f %.1e | %.1e %.1e' % (
                    case, th, L, d, kind, M.nl, len(sJ.dg), min(l['area'] for l in M.leaves), mr[0], mr[1],
                    mJ[0], mJ[1], mJ2[0], fac(uJ), sJ.condS, sJ.offpos, mF[0], mF[1], fac(uF), sF.condS, fac(uC), mC[0], mW[0], mW2[0]), flush=True)
