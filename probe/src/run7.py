"""(1) The throat with the scalar part in 50-digit arithmetic beside doubles.
(2) A sliver between two large pieces (one wedge body along a lattice line, apex a length s before a vertex)."""
import sys, numpy as np
from gs2d import *
which = sys.argv[1]
if which == 'hp':
    print('L cx l | leaves | cond S | doubles: rows after pass 1, 2 | scalar part in 50 digits: rows after pass 1, 2, rounding-scale measure | factor (50 digits; root reference)')
    for L in (0, 1):
        for cx in (0.0, 0.3):
            for l in (5e-2, 5e-3, 5e-4, 5e-5, 5e-6):
                try:
                    M = make_throat(L, l, cx)
                    st = Start(M, 'J')
                    D = np.vstack(M.roots) / st.dg
                    g = data(st, 'forced')
                    o = []
                    for hp in (False, True):
                        if not hp and st.cf is None:
                            o += ['fact.fails', '-']
                            continue
                        u = np.zeros(len(st.dg))
                        for it in range(2):
                            u = u + st.apply(g - st.Bh @ u, hp=hp)
                            r = st.Bh @ u - g
                            o.append('%.1e' % (np.abs(r).max() / np.abs(g).max()))
                    rT = (np.abs(r) / (np.abs(st.Bh) @ np.abs(u) + np.abs(g))).max()
                    try:
                        ur, Er = reference_qr(st, g)
                        fac = '%.3f' % np.sqrt(np.sum((D @ u) ** 2) / Er)
                    except Exception:
                        fac = 'FAIL'
                    print('%d %.1f %.0e | %d | %.1e | %s %s | %s %s %.1e | %s' % (L, cx, l, M.nl, st.condS, o[0], o[1], o[2], o[3], rT, fac), flush=True)
                except Exception as e:
                    print('%d %.1f %.0e | FAIL %s' % (L, cx, l, repr(e)[:150]), flush=True)
else:
    print('L s kind | leaves parts-on-the-line | cond S | G1 rows after pass 1, 2 | G1 factor | G4 factor, cond')
    for L in (0, 1):
        for s_ in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8):
            try:
                M = make_throat(L, 0.0, 1.0 - s_, single=True)
                st = Start(M, 'J')
                sB = StartBlock(st)
                D = np.vstack(M.roots) / st.dg
                cross = sum(1 for k in M.segs if k[0] == 1 and k[1] == 3 * M.U and len(M.segs[k]) == 3)
                for kind in ('forced', 'smooth', 'white'):
                    g = data(st, kind)
                    u = st.apply(g); r1 = np.abs(st.Bh @ u - g).max() / np.abs(g).max()
                    u = u + st.apply(g - st.Bh @ u); r2 = np.abs(st.Bh @ u - g).max() / np.abs(g).max()
                    ur, Er = reference_qr(st, g)
                    ub = sB.apply(g)
                    print('%d %.0e %s | %d %d | %.1e | %.1e %.1e | %.3f | %.3f %.1e' % (L, s_, kind, M.nl, cross, st.condS, r1, r2, np.sqrt(np.sum((D @ u) ** 2) / Er), np.sqrt(np.sum((D @ ub) ** 2) / Er), sB.condS), flush=True)
            except Exception as e:
                print('%d %.0e | FAIL %s' % (L, s_, repr(e)[:150]), flush=True)
