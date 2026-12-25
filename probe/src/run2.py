"""Random walls: rows left by the start, its factor, and the planted error's detection."""
import sys, numpy as np
from gs2d import *
seed, ntr = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
print('trial L case theta d | leaves dofs hang2 minarea | kind | ref rowS rowT | J rowS rowT fac | F rowS rowT fac | wrongJ rowS rowS2 | wrongF rowS')
for tr in range(ntr):
    L = int(rng.integers(1, 3))
    case = ['fine', 'corner_if', 'mid_if', 'hang_if', 'mid_if2'][int(rng.integers(0, 5 if L == 2 else 4))]
    th = rng.uniform(25, 65) + 90 * int(rng.integers(0, 4))
    d = float(rng.choice([-1, 1]) * 10 ** rng.uniform(-7, -2))
    try:
        M = make(6, L, case, np.radians(th), d)
        sJ, sF, sW, sWF = Start(M, 'J'), Start(M, 'F'), Start(M, 'J', wrong=True), Start(M, 'F', wrong=True)
        h2 = sum(1 for (_, _, keys) in M.hang if len(keys) == 2 and all(len(M.segs[k]) == 3 for k in keys))
        for kind in ('smooth', 'white'):
            g = data(sJ, kind, seed=tr)
            ur, strength, cS = reference(sJ, g)
            Er = ur @ sJ.Kh @ ur
            fac = lambda u: np.sqrt(u @ sJ.Kh @ u / Er)
            uJ, uF, uW, uWF = sJ.apply(g), sF.apply(g), sW.apply(g), sWF.apply(g)
            uW2 = uW + sW.apply(g - sW.Bh @ uW)
            mr, mJ, mF, mW, mW2, mWF = [measures(sJ, g, u, strength) for u in (ur, uJ, uF, uW, uW2, uWF)]
            print('%d %d %s %.2f %.2e | %d %d %d %.1e | %s | %.1e %.1e | %.1e %.1e %.3f | %.1e %.1e %.3f | %.1e %.1e | %.1e' % (
                tr, L, case, th, d, M.nl, len(sJ.dg), h2, min(l['area'] for l in M.leaves), kind, mr[0], mr[1],
                mJ[0], mJ[1], fac(uJ), mF[0], mF[1], fac(uF), mW[0], mW2[0], mWF[0]), flush=True)
    except Exception as e:
        print('%d %d %s %.2f %.2e | FAIL %s' % (tr, L, case, th, d, repr(e)[:120]), flush=True)
