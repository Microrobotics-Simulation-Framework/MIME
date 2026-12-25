import sys, numpy as np
from gs2d import *
np.set_printoptions(linewidth=200, precision=3)
for L in (0, 1, 2):
    for case, th in (('fine', 40), ('corner_if', 50), ('mid_if', 130)):
        M = make(6, L, case, np.radians(th), 1e-3)
        st = Start(M, 'J')
        # assembly controls
        s0 = np.abs(M.B[0::3].sum(0)).max() / np.abs(M.B[0::3]).max()
        dv = np.abs(M.B - M.Bd).max(1) / np.abs(M.Bd).max(1)
        comp = len(set(sum(([a, b] for a, b in M.edges), [])))
        print(L, case, 'leaves', M.nl, 'dofs', len(st.dg), 'own', int(M.own.sum()), 'minarea %.1e' % min(l['area'] for l in M.leaves),
              'hang', len(M.hang), '| sum0 %.1e parts-vs-div %.1e ownface %.1e' % (s0, dv.max(), M.own_face_max), 'edges', len(M.edges), 'nodes in edges', comp)
        for kind in ('smooth', 'white'):
            g = data(st, kind)
            ur, strength, cS = reference(st, g)
            Er = ur @ st.Kh @ ur
            out = [kind, 'ref rows %.1e' % measures(st, g, ur, strength)]
            for var in ('J', 'F'):
                for wrong in (False, True):
                    s2 = Start(M, var, wrong=wrong)
                    u = s2.apply(g)
                    u2 = u + s2.apply(g - s2.Bh @ u)
                    out.append('%s%s r1 %.1e r2 %.1e fac %.3f cS %.1e' % (var, 'w' if wrong else '', measures(s2, g, u, strength), measures(s2, g, u2, strength), np.sqrt(u @ st.Kh @ u / Er), s2.condS))
            print('   ', '  '.join(out))
